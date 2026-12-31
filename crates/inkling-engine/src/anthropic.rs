//! Standalone Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`) adapter.
//!
//! Architecture:
//! - Strictly isolated from OpenAI `/v1/chat/completions` and `/v1/completions` paths (zero latency
//!   or allocation impact on unconstrained benchmark traffic).
//! - Reuses `server.rs`'s existing engine dispatch boundary (`dispatch_generation`), marker parser
//!   (`InklingStreamParser`), incremental UTF-8 decoder (`IncrementalUtf8Decoder`), stop matcher
//!   (`StopMatcher`), and `vision.rs` preprocessor without modifying any CUDA kernel.

use crate::server::{
    dispatch_generation, next_request_id, parse_stop_sequences, validate_generation_bounds,
    validate_prompt_token_ids, write_sse_named_event, DispatchErr, EngineMsg,
    IncrementalUtf8Decoder, InklingStreamParser, ParsedToolCall, ServerMeta, StopMatcher,
    StreamChunkOut,
};
use crate::vision::{self, PreprocessedImage};
use inkling_core::template::{
    render_chat_template, validate_assistant_tool_call_arguments, ChatMessage, ReasoningEffort,
    ToolCall, ToolFunctionCall,
};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::io::Write;
use std::net::TcpStream;
use std::sync::{mpsc, Arc};

const MAX_ANTHROPIC_STOP_SEQUENCES: usize = 16;

#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicMessagesRequest {
    pub model: String,
    pub max_tokens: usize,
    #[serde(default)]
    pub system: Option<Value>,
    pub messages: Vec<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub thinking: Option<Value>,
    #[serde(default)]
    pub stop_sequences: Option<Value>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    #[allow(dead_code)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    #[allow(dead_code)]
    pub metadata: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicCountTokensRequest {
    #[allow(dead_code)]
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub system: Option<Value>,
    pub messages: Vec<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub thinking: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum AnthropicToolChoice {
    Auto,
    Any,
    None,
    Tool(String),
}

struct PreparedAnthropicRequest {
    messages: Vec<ChatMessage>,
    tools: Option<Vec<Value>>,
    tool_choice: AnthropicToolChoice,
    disable_parallel_tool_use: bool,
    effort: Option<ReasoningEffort>,
    force_text_prefix: bool,
    stop_sequences: Vec<String>,
    image_data_urls: Vec<String>,
}

pub(crate) fn anthropic_error_json(err_type: &str, message: &str) -> Value {
    json!({
        "type": "error",
        "error": {
            "type": err_type,
            "message": message
        }
    })
}

pub(crate) fn send_anthropic_error(
    stream: &mut TcpStream,
    status: &str,
    req_id: &str,
    cors_origin: &str,
    err_type: &str,
    message: &str,
) {
    let body = anthropic_error_json(err_type, message);
    let _ = crate::server::send_json_with_headers(stream, status, &body, req_id, cors_origin, true);
}

fn write_anthropic_sse_headers(
    stream: &mut TcpStream,
    req_id: &str,
    cors_origin: &str,
    sampling_disclosed: bool,
) -> std::io::Result<()> {
    let extra = if sampling_disclosed {
        "X-Inkling-Sampling: greedy-only\r\n"
    } else {
        ""
    };
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nX-Request-Id: {req_id}\r\nRequest-Id: {req_id}\r\nAccess-Control-Allow-Origin: {cors_origin}\r\nAccess-Control-Expose-Headers: X-Request-Id, Request-Id, X-Inkling-Sampling\r\n{extra}Connection: close\r\n\r\n"
    );
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn parse_anthropic_system(system: Option<&Value>) -> Result<Option<String>, String> {
    let Some(sys) = system else {
        return Ok(None);
    };
    match sys {
        Value::Null => Ok(None),
        Value::String(s) => Ok(if s.is_empty() { None } else { Some(s.clone()) }),
        Value::Array(arr) => {
            let mut parts = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let obj = item
                    .as_object()
                    .ok_or_else(|| format!("system[{idx}] must be a text block object"))?;
                let btype = obj
                    .get("type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if btype != "text" {
                    return Err(format!("system[{idx}].type '{btype}' is unsupported (expected 'text')"));
                }
                let txt = obj
                    .get("text")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| format!("system[{idx}].text must be a string"))?;
                parts.push(txt.to_string());
            }
            if parts.is_empty() {
                Ok(None)
            } else {
                Ok(Some(parts.join("\n")))
            }
        }
        _ => Err("system must be a string or an array of text blocks".to_string()),
    }
}

fn parse_anthropic_tools(tools: Option<&[Value]>) -> Result<Option<Vec<Value>>, String> {
    let Some(list) = tools else {
        return Ok(None);
    };
    if list.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(list.len());
    for (idx, t) in list.iter().enumerate() {
        let obj = t
            .as_object()
            .ok_or_else(|| format!("tools[{idx}] must be an object"))?;
        let name = obj
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| format!("tools[{idx}].name must be a non-empty string"))?;
        let description = obj
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let schema = match obj.get("input_schema") {
            Some(Value::Object(m)) => Value::Object(m.clone()),
            Some(_) => {
                return Err(format!("tools[{idx}].input_schema must be a JSON object"));
            }
            None => Value::Object(Map::new()),
        };
        out.push(json!({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": schema
            }
        }));
    }
    Ok(Some(out))
}

fn parse_anthropic_tool_choice(
    val: Option<&Value>,
    declared_tools: Option<&[Value]>,
) -> Result<(AnthropicToolChoice, bool), String> {
    let Some(v) = val else {
        return Ok((AnthropicToolChoice::Auto, false));
    };
    if v.is_null() {
        return Ok((AnthropicToolChoice::Auto, false));
    }
    let obj = v
        .as_object()
        .ok_or_else(|| "tool_choice must be an object".to_string())?;
    let disable_parallel = obj
        .get("disable_parallel_tool_use")
        .and_then(|b| b.as_bool())
        .unwrap_or(false);
    let tc_type = obj
        .get("type")
        .and_then(|s| s.as_str())
        .ok_or_else(|| "tool_choice.type is required".to_string())?;
    let has_tools = declared_tools.is_some_and(|t| !t.is_empty());
    let policy = match tc_type {
        "auto" => AnthropicToolChoice::Auto,
        "none" => AnthropicToolChoice::None,
        "any" => {
            if !has_tools {
                return Err("tool_choice.type='any' requires non-empty tools".to_string());
            }
            AnthropicToolChoice::Any
        }
        "tool" => {
            let name = obj
                .get("name")
                .and_then(|s| s.as_str())
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "tool_choice.name must be a non-empty string when type='tool'".to_string())?;
            let found = declared_tools.is_some_and(|list| {
                list.iter().any(|t| {
                    t.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                        == Some(name)
                })
            });
            if !found {
                return Err(format!("tool_choice.name '{name}' is not declared in tools"));
            }
            AnthropicToolChoice::Tool(name.to_string())
        }
        other => {
            return Err(format!("unsupported tool_choice.type '{other}'"));
        }
    };
    Ok((policy, disable_parallel))
}

fn parse_anthropic_thinking(val: Option<&Value>) -> Result<(Option<ReasoningEffort>, bool), String> {
    let Some(v) = val else {
        // Default: thinking enabled at standard default unless disabled explicitly.
        return Ok((None, false));
    };
    if v.is_null() {
        return Ok((None, false));
    }
    let obj = v
        .as_object()
        .ok_or_else(|| "thinking must be an object".to_string())?;
    match obj.get("type").and_then(|s| s.as_str()) {
        Some("disabled") => Ok((Some(ReasoningEffort::None), true)),
        Some("enabled") => {
            let eff = match obj.get("budget_tokens").and_then(|b| b.as_u64()) {
                Some(0) => ReasoningEffort::None,
                Some(1..=1024) => ReasoningEffort::Low,
                Some(1025..=4096) => ReasoningEffort::Medium,
                Some(4097..=16384) => ReasoningEffort::High,
                Some(_) => ReasoningEffort::XHigh,
                None => ReasoningEffort::Medium,
            };
            Ok((Some(eff), eff == ReasoningEffort::None))
        }
        Some("adaptive") => Ok((Some(ReasoningEffort::Medium), false)),
        Some(other) => Err(format!("unsupported thinking.type '{other}'")),
        None => Err("thinking.type is required".to_string()),
    }
}

fn translate_anthropic_image_source(source: &Value, ctx: &str) -> Result<String, String> {
    let obj = source
        .as_object()
        .ok_or_else(|| format!("{ctx}.source must be an object"))?;
    let stype = obj
        .get("type")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("{ctx}.source.type is required"))?;
    if stype != "base64" {
        return Err(format!("{ctx}.source.type '{stype}' is unsupported (only 'base64' is accepted in Phase A)"));
    }
    let media_type = obj
        .get("media_type")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("{ctx}.source.media_type is required"))?;
    let data = obj
        .get("data")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("{ctx}.source.data is required"))?;
    Ok(format!("data:{media_type};base64,{data}"))
}

fn translate_tool_result_content(raw: Option<&Value>, is_error: bool, ctx: &str) -> Result<Value, String> {
    let Some(val) = raw else {
        return Ok(Value::String(String::new()));
    };
    match val {
        Value::String(s) => {
            if is_error && !s.starts_with("[ERROR]") {
                Ok(Value::String(format!("[ERROR] {s}")))
            } else {
                Ok(Value::String(s.clone()))
            }
        }
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            if is_error {
                out.push(json!({"type": "text", "text": "[ERROR]"}));
            }
            for (i, item) in arr.iter().enumerate() {
                let obj = item
                    .as_object()
                    .ok_or_else(|| format!("{ctx}.content[{i}] must be an object"))?;
                match obj.get("type").and_then(|v| v.as_str()) {
                    Some("text") => {
                        let txt = obj
                            .get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        out.push(json!({"type": "text", "text": txt}));
                    }
                    Some("image") => {
                        let url = translate_anthropic_image_source(
                            obj.get("source")
                                .ok_or_else(|| format!("{ctx}.content[{i}].source is required"))?,
                            &format!("{ctx}.content[{i}]"),
                        )?;
                        out.push(json!({"type": "image_url", "image_url": {"url": url}}));
                    }
                    Some(other) => {
                        return Err(format!("{ctx}.content[{i}].type '{other}' is unsupported"));
                    }
                    None => {
                        return Err(format!("{ctx}.content[{i}].type is required"));
                    }
                }
            }
            Ok(Value::Array(out))
        }
        _ => Err(format!("{ctx}.content must be a string or content block array")),
    }
}

fn prepare_anthropic_request(
    system: Option<&Value>,
    raw_messages: &[Value],
    raw_tools: Option<&[Value]>,
    raw_tool_choice: Option<&Value>,
    raw_thinking: Option<&Value>,
    raw_stops: Option<&Value>,
) -> Result<PreparedAnthropicRequest, String> {
    if raw_messages.is_empty() {
        return Err("messages must be non-empty".to_string());
    }
    let system_text = parse_anthropic_system(system)?;
    let declared_tools = parse_anthropic_tools(raw_tools)?;
    let (tool_choice, disable_parallel_tool_use) =
        parse_anthropic_tool_choice(raw_tool_choice, declared_tools.as_deref())?;
    let (effort, thinking_disabled) = parse_anthropic_thinking(raw_thinking)?;
    let stop_sequences = parse_stop_sequences(raw_stops, MAX_ANTHROPIC_STOP_SEQUENCES)?;

    let mut messages: Vec<ChatMessage> = Vec::with_capacity(raw_messages.len() + 2);
    if let Some(sys) = system_text {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: Some(Value::String(sys)),
            name: None,
            tool_call_id: None,
            reasoning_content: None,
            tool_calls: None,
        });
    }

    let mut image_data_urls: Vec<String> = Vec::new();
    for (idx, msg_val) in raw_messages.iter().enumerate() {
        let obj = msg_val
            .as_object()
            .ok_or_else(|| format!("messages[{idx}] must be an object"))?;
        let role = obj
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("messages[{idx}].role is required"))?;
        if role != "user" && role != "assistant" {
            return Err(format!(
                "messages[{idx}].role '{role}' is invalid (expected 'user' or 'assistant')"
            ));
        }
        let content_val = obj
            .get("content")
            .ok_or_else(|| format!("messages[{idx}].content is required"))?;

        match content_val {
            Value::String(s) => {
                messages.push(ChatMessage {
                    role: role.to_string(),
                    content: Some(Value::String(s.clone())),
                    name: None,
                    tool_call_id: None,
                    reasoning_content: None,
                    tool_calls: None,
                });
            }
            Value::Array(blocks) => {
                if role == "user" {
                    let mut pending_parts: Vec<Value> = Vec::new();
                    let flush_user_parts = |out: &mut Vec<ChatMessage>, parts: &mut Vec<Value>| {
                        if !parts.is_empty() {
                            out.push(ChatMessage {
                                role: "user".to_string(),
                                content: Some(Value::Array(std::mem::take(parts))),
                                name: None,
                                tool_call_id: None,
                                reasoning_content: None,
                                tool_calls: None,
                            });
                        }
                    };
                    for (bidx, b) in blocks.iter().enumerate() {
                        let bctx = format!("messages[{idx}].content[{bidx}]");
                        let bobj = b
                            .as_object()
                            .ok_or_else(|| format!("{bctx} must be an object"))?;
                        match bobj.get("type").and_then(|v| v.as_str()) {
                            Some("text") => {
                                let txt = bobj
                                    .get("text")
                                    .and_then(|v| v.as_str())
                                    .ok_or_else(|| format!("{bctx}.text must be a string"))?;
                                pending_parts.push(json!({"type": "text", "text": txt}));
                            }
                            Some("image") => {
                                let url = translate_anthropic_image_source(
                                    bobj.get("source")
                                        .ok_or_else(|| format!("{bctx}.source is required"))?,
                                    &bctx,
                                )?;
                                image_data_urls.push(url.clone());
                                pending_parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
                            }
                            Some("tool_result") => {
                                flush_user_parts(&mut messages, &mut pending_parts);
                                let tid = bobj
                                    .get("tool_use_id")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                                    .ok_or_else(|| format!("{bctx}.tool_use_id must be a non-empty string"))?;
                                let is_error = bobj
                                    .get("is_error")
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(false);
                                let res_content = translate_tool_result_content(
                                    bobj.get("content"),
                                    is_error,
                                    &bctx,
                                )?;
                                if let Value::Array(ref arr) = res_content {
                                    for part in arr {
                                        if let Some(u) = part
                                            .get("image_url")
                                            .and_then(|iu| iu.get("url"))
                                            .and_then(|s| s.as_str())
                                        {
                                            image_data_urls.push(u.to_string());
                                        }
                                    }
                                }
                                messages.push(ChatMessage {
                                    role: "tool".to_string(),
                                    content: Some(res_content),
                                    name: None,
                                    tool_call_id: Some(tid.to_string()),
                                    reasoning_content: None,
                                    tool_calls: None,
                                });
                            }
                            Some(other) => {
                                return Err(format!("{bctx}.type '{other}' is unsupported for user role"));
                            }
                            None => {
                                return Err(format!("{bctx}.type is required"));
                            }
                        }
                    }
                    flush_user_parts(&mut messages, &mut pending_parts);
                } else {
                    let mut text_parts: Vec<String> = Vec::new();
                    let mut thinking_parts: Vec<String> = Vec::new();
                    let mut tool_calls: Vec<ToolCall> = Vec::new();
                    for (bidx, b) in blocks.iter().enumerate() {
                        let bctx = format!("messages[{idx}].content[{bidx}]");
                        let bobj = b
                            .as_object()
                            .ok_or_else(|| format!("{bctx} must be an object"))?;
                        match bobj.get("type").and_then(|v| v.as_str()) {
                            Some("text") => {
                                let txt = bobj
                                    .get("text")
                                    .and_then(|v| v.as_str())
                                    .ok_or_else(|| format!("{bctx}.text must be a string"))?;
                                text_parts.push(txt.to_string());
                            }
                            Some("thinking") => {
                                let txt = bobj
                                    .get("thinking")
                                    .and_then(|v| v.as_str())
                                    .ok_or_else(|| format!("{bctx}.thinking must be a string"))?;
                                if !txt.is_empty() {
                                    thinking_parts.push(txt.to_string());
                                }
                            }
                            Some("redacted_thinking") => {
                                // Ignore opaque redacted thinking blobs cleanly during template translation.
                            }
                            Some("tool_use") => {
                                let tid = bobj
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                                    .ok_or_else(|| format!("{bctx}.id must be a non-empty string"))?;
                                let name = bobj
                                    .get("name")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                                    .ok_or_else(|| format!("{bctx}.name must be a non-empty string"))?;
                                let input = bobj
                                    .get("input")
                                    .cloned()
                                    .unwrap_or_else(|| Value::Object(Map::new()));
                                if !input.is_object() {
                                    return Err(format!("{bctx}.input must be a JSON object"));
                                }
                                tool_calls.push(ToolCall {
                                    id: Some(tid.to_string()),
                                    function: ToolFunctionCall {
                                        name: name.to_string(),
                                        arguments: input,
                                    },
                                });
                            }
                            Some(other) => {
                                return Err(format!("{bctx}.type '{other}' is unsupported for assistant role"));
                            }
                            None => {
                                return Err(format!("{bctx}.type is required"));
                            }
                        }
                    }
                    let content_str = if text_parts.is_empty() {
                        None
                    } else {
                        Some(Value::String(text_parts.join("")))
                    };
                    let reasoning_content = if thinking_parts.is_empty() {
                        None
                    } else {
                        Some(thinking_parts.join("\n"))
                    };
                    messages.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: content_str,
                        name: None,
                        tool_call_id: None,
                        reasoning_content,
                        tool_calls: if tool_calls.is_empty() { None } else { Some(tool_calls) },
                    });
                }
            }
            _ => {
                return Err(format!("messages[{idx}].content must be a string or content block array"));
            }
        }
    }

    validate_assistant_tool_call_arguments(&messages)?;

    // Apply tool_choice hints strictly when requested.
    let active_tools = match &tool_choice {
        AnthropicToolChoice::None => None,
        AnthropicToolChoice::Any => {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: Some(Value::String(
                    "You must respond by calling one of the declared tools.".to_string(),
                )),
                name: None,
                tool_call_id: None,
                reasoning_content: None,
                tool_calls: None,
            });
            declared_tools
        }
        AnthropicToolChoice::Tool(name) => {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: Some(Value::String(format!(
                    "You must respond by calling the tool named `{name}`."
                ))),
                name: None,
                tool_call_id: None,
                reasoning_content: None,
                tool_calls: None,
            });
            declared_tools
        }
        AnthropicToolChoice::Auto => declared_tools,
    };

    let has_tools = active_tools.as_deref().is_some_and(|t| !t.is_empty());
    let last_not_assistant = messages.last().is_some_and(|m| m.role != "assistant");
    let force_text_prefix = thinking_disabled && !has_tools && last_not_assistant;

    Ok(PreparedAnthropicRequest {
        messages,
        tools: active_tools,
        tool_choice,
        disable_parallel_tool_use,
        effort,
        force_text_prefix,
        stop_sequences,
        image_data_urls,
    })
}

fn encode_prepared_prompt(
    prep: &PreparedAnthropicRequest,
    meta: &ServerMeta,
) -> Result<(Vec<u32>, Option<Vec<(PreprocessedImage, usize)>>), (String, &'static str, &'static str)> {
    let mut decoded_images: Vec<PreprocessedImage> = Vec::with_capacity(prep.image_data_urls.len());
    for u in &prep.image_data_urls {
        let raw = vision::decode_data_url(u)
            .map_err(|e| (e.to_string(), "400 Bad Request", "invalid_request_error"))?;
        let im = vision::preprocess_image_bytes(&raw)
            .map_err(|e| (e.to_string(), "400 Bad Request", "invalid_request_error"))?;
        decoded_images.push(im);
    }

    let mut rendered = render_chat_template(
        &prep.messages,
        prep.tools.as_deref(),
        prep.effort,
        false,
    );
    if prep.force_text_prefix {
        rendered.push_str("<|message_model|><|content_text|>");
    }
    let enc = meta
        .tokenizer
        .encode(rendered.as_str(), false)
        .map_err(|e| (format!("tokenization failed: {e}"), "500 Internal Server Error", "api_error"))?;

    if decoded_images.is_empty() {
        return Ok((enc.get_ids().to_vec(), None));
    }

    let extra: usize = decoded_images.iter().map(|im| im.num_tokens()).sum();
    let mut expanded = Vec::with_capacity(enc.get_ids().len() + extra);
    let mut img_iter = decoded_images.into_iter();
    let mut vis_list = Vec::with_capacity(prep.image_data_urls.len());
    for &tok in enc.get_ids() {
        if tok == vision::IMAGE_TOKEN_ID {
            let Some(im) = img_iter.next() else {
                return Err((
                    "image placeholder count exceeds provided images".to_string(),
                    "400 Bad Request",
                    "invalid_request_error",
                ));
            };
            let start = expanded.len();
            let nt = im.num_tokens();
            expanded.resize(start + nt, vision::IMAGE_TOKEN_ID);
            vis_list.push((im, start));
        } else {
            expanded.push(tok);
        }
    }
    if img_iter.next().is_some() {
        return Err((
            "provided more images than image placeholders".to_string(),
            "400 Bad Request",
            "invalid_request_error",
        ));
    }
    Ok((expanded, Some(vis_list)))
}

fn tool_call_allowed_declared(
    policy: &AnthropicToolChoice,
    name: &str,
    tools: Option<&[Value]>,
) -> bool {
    let declared = tools.is_some_and(|list| {
        list.iter().any(|t| {
            t.get("name")
                .or_else(|| t.get("function").and_then(|f| f.get("name")))
                .and_then(|n| n.as_str())
                == Some(name)
        })
    });
    match policy {
        AnthropicToolChoice::None => false,
        AnthropicToolChoice::Tool(target) => name == target && declared,
        AnthropicToolChoice::Auto | AnthropicToolChoice::Any => declared,
    }
}

fn anthropic_tool_choice_satisfied(policy: &AnthropicToolChoice, emitted_tools: usize) -> bool {
    match policy {
        AnthropicToolChoice::Any | AnthropicToolChoice::Tool(_) => emitted_tools > 0,
        AnthropicToolChoice::Auto | AnthropicToolChoice::None => true,
    }
}

fn tool_input_object(args_json: &str) -> Value {
    match serde_json::from_str::<Value>(args_json) {
        Ok(Value::Object(m)) => Value::Object(m),
        _ => Value::Object(Map::new()),
    }
}

pub(crate) fn handle_count_tokens(
    stream: &mut TcpStream,
    body: &[u8],
    meta: &Arc<ServerMeta>,
    req_id: &str,
    cors_origin: &str,
) {
    let req: AnthropicCountTokensRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            send_anthropic_error(
                stream,
                "400 Bad Request",
                req_id,
                cors_origin,
                "invalid_request_error",
                &format!("invalid count_tokens JSON: {e}"),
            );
            return;
        }
    };
    let prep = match prepare_anthropic_request(
        req.system.as_ref(),
        &req.messages,
        req.tools.as_deref(),
        req.tool_choice.as_ref(),
        req.thinking.as_ref(),
        None,
    ) {
        Ok(p) => p,
        Err(msg) => {
            send_anthropic_error(stream, "400 Bad Request", req_id, cors_origin, "invalid_request_error", &msg);
            return;
        }
    };
    match encode_prepared_prompt(&prep, meta) {
        Ok((ids, _)) => {
            let _ = crate::server::send_json_with_headers(
                stream,
                "200 OK",
                &json!({"input_tokens": ids.len()}),
                req_id,
                cors_origin,
                true,
            );
        }
        Err((msg, status, etype)) => {
            send_anthropic_error(stream, status, req_id, cors_origin, etype, &msg);
        }
    }
}

pub(crate) fn handle_messages(
    stream: &mut TcpStream,
    body: &[u8],
    tx: &mpsc::SyncSender<EngineMsg>,
    meta: &Arc<ServerMeta>,
    req_id: &str,
    cors_origin: &str,
) {
    let req: AnthropicMessagesRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            send_anthropic_error(
                stream,
                "400 Bad Request",
                req_id,
                cors_origin,
                "invalid_request_error",
                &format!("invalid messages JSON: {e}"),
            );
            return;
        }
    };
    if req.max_tokens == 0 {
        send_anthropic_error(
            stream,
            "400 Bad Request",
            req_id,
            cors_origin,
            "invalid_request_error",
            "max_tokens must be >= 1",
        );
        return;
    }
    if let Some(t) = req.temperature {
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            send_anthropic_error(
                stream,
                "400 Bad Request",
                req_id,
                cors_origin,
                "invalid_request_error",
                "temperature must be a finite number in [0.0, 1.0]",
            );
            return;
        }
        if t != 0.0 && crate::server::strict_sampling_enabled() {
            send_anthropic_error(
                stream,
                "400 Bad Request",
                req_id,
                cors_origin,
                "invalid_request_error",
                "greedy-only backend: nonzero temperature is unsupported (unset INKLING_STRICT_SAMPLING to allow fallback)",
            );
            return;
        }
    }
    if let Some(p) = req.top_p {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            send_anthropic_error(
                stream,
                "400 Bad Request",
                req_id,
                cors_origin,
                "invalid_request_error",
                "top_p must be a finite number in (0.0, 1.0]",
            );
            return;
        }
        if p != 1.0 && crate::server::strict_sampling_enabled() {
            send_anthropic_error(
                stream,
                "400 Bad Request",
                req_id,
                cors_origin,
                "invalid_request_error",
                "greedy-only backend: top_p != 1.0 is unsupported (unset INKLING_STRICT_SAMPLING to allow fallback)",
            );
            return;
        }
    }

    let prep = match prepare_anthropic_request(
        req.system.as_ref(),
        &req.messages,
        req.tools.as_deref(),
        req.tool_choice.as_ref(),
        req.thinking.as_ref(),
        req.stop_sequences.as_ref(),
    ) {
        Ok(p) => p,
        Err(msg) => {
            send_anthropic_error(stream, "400 Bad Request", req_id, cors_origin, "invalid_request_error", &msg);
            return;
        }
    };

    let (prompt_ids, vision_payload) = match encode_prepared_prompt(&prep, meta) {
        Ok(v) => v,
        Err((msg, status, etype)) => {
            send_anthropic_error(stream, status, req_id, cors_origin, etype, &msg);
            return;
        }
    };
    if let Err(msg) = validate_prompt_token_ids(&prompt_ids) {
        send_anthropic_error(stream, "400 Bad Request", req_id, cors_origin, "invalid_request_error", &msg);
        return;
    }
    if let Err(msg) = validate_generation_bounds(prompt_ids.len(), req.max_tokens, meta.max_context_tokens) {
        send_anthropic_error(stream, "400 Bad Request", req_id, cors_origin, "invalid_request_error", &msg);
        return;
    }

    let slot = match meta.resolve_slot(&req.model) {
        Ok(s) => s,
        Err(e) => {
            send_anthropic_error(stream, "404 Not Found", req_id, cors_origin, "not_found_error", &e.to_string());
            return;
        }
    };

    let msg_id = next_request_id("msg");
    if req.stream {
        if write_anthropic_sse_headers(stream, req_id, cors_origin, true).is_err() {
            return;
        }
        let msg_start = json!({
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": req.model,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {
                    "input_tokens": prompt_ids.len(),
                    "output_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0
                }
            }
        });
        if write_sse_named_event(stream, "message_start", &msg_start).is_err() {
            return;
        }

        let mut decoder = IncrementalUtf8Decoder::new(req.max_tokens);
        let mut parser = if prep.force_text_prefix {
            InklingStreamParser::new_in_text(false)
        } else {
            InklingStreamParser::new(false)
        };
        let mut stop_matcher = if prep.stop_sequences.is_empty() {
            None
        } else {
            Some(StopMatcher::new(prep.stop_sequences.clone()))
        };
        let mut matched_stop: Option<String> = None;
        let mut open_block_idx: Option<usize> = None;
        let mut open_block_kind: Option<&'static str> = None;
        let mut next_block_idx: usize = 0;
        let mut emitted_tools: usize = 0;
        let mut client_ok = true;

        let close_open_block = |stream: &mut TcpStream,
                                open_idx: &mut Option<usize>,
                                open_kind: &mut Option<&'static str>|
         -> bool {
            if let Some(idx) = open_idx.take() {
                *open_kind = None;
                return write_sse_named_event(
                    stream,
                    "content_block_stop",
                    &json!({"type": "content_block_stop", "index": idx}),
                )
                .is_ok();
            }
            true
        };

        let mut emit_out = |stream: &mut TcpStream,
                            stop_matcher: &mut Option<StopMatcher>,
                            matched_stop: &mut Option<String>,
                            out: StreamChunkOut|
         -> bool {
            if let Some(rs) = out.reasoning {
                if !rs.is_empty() {
                    if open_block_kind != Some("thinking") {
                        if !close_open_block(stream, &mut open_block_idx, &mut open_block_kind) {
                            return false;
                        }
                        let idx = next_block_idx;
                        next_block_idx += 1;
                        if write_sse_named_event(
                            stream,
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {"type": "thinking", "thinking": "", "signature": ""}
                            }),
                        )
                        .is_err()
                        {
                            return false;
                        }
                        open_block_idx = Some(idx);
                        open_block_kind = Some("thinking");
                    }
                    let idx = open_block_idx.unwrap();
                    if write_sse_named_event(
                        stream,
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "thinking_delta", "thinking": rs}
                        }),
                    )
                    .is_err()
                    {
                        return false;
                    }
                }
            }

            if let Some(cs) = out.content {
                let emit_txt = if let Some(sm) = stop_matcher.as_mut() {
                    let (prefix, hit) = sm.push(&cs);
                    if let Some(s) = hit {
                        *matched_stop = Some(s);
                    }
                    prefix
                } else {
                    cs
                };
                if !emit_txt.is_empty() {
                    if open_block_kind != Some("text") {
                        if !close_open_block(stream, &mut open_block_idx, &mut open_block_kind) {
                            return false;
                        }
                        let idx = next_block_idx;
                        next_block_idx += 1;
                        if write_sse_named_event(
                            stream,
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {"type": "text", "text": ""}
                            }),
                        )
                        .is_err()
                        {
                            return false;
                        }
                        open_block_idx = Some(idx);
                        open_block_kind = Some("text");
                    }
                    let idx = open_block_idx.unwrap();
                    if write_sse_named_event(
                        stream,
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "text_delta", "text": emit_txt}
                        }),
                    )
                    .is_err()
                    {
                        return false;
                    }
                }
                if matched_stop.is_some() {
                    return false;
                }
            }

            for tc in out.tool_calls {
                if !tool_call_allowed_declared(&prep.tool_choice, &tc.name, prep.tools.as_deref()) {
                    continue;
                }
                if prep.disable_parallel_tool_use && emitted_tools >= 1 {
                    continue;
                }
                if !close_open_block(stream, &mut open_block_idx, &mut open_block_kind) {
                    return false;
                }
                let idx = next_block_idx;
                next_block_idx += 1;
                emitted_tools += 1;
                if write_sse_named_event(
                    stream,
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": {}
                        }
                    }),
                )
                .is_err()
                {
                    return false;
                }
                if !tc.arguments.is_empty()
                    && write_sse_named_event(
                        stream,
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": tc.arguments
                            }
                        }),
                    )
                    .is_err()
                {
                    return false;
                }
                if write_sse_named_event(
                    stream,
                    "content_block_stop",
                    &json!({"type": "content_block_stop", "index": idx}),
                )
                .is_err()
                {
                    return false;
                }
            }
            true
        };

        let tok_cb = Arc::clone(&meta.tokenizer);
        let mut streamed_token_count = 0usize;
        let mut on_tokens = |ids: &[u32]| -> bool {
            streamed_token_count += ids.len();
            let text_delta = decoder.push(&tok_cb, ids);
            if !text_delta.is_empty() {
                let out = parser.push(&text_delta);
                if !emit_out(stream, &mut stop_matcher, &mut matched_stop, out) {
                    if matched_stop.is_none() {
                        client_ok = false;
                    }
                    return false;
                }
            }
            client_ok && matched_stop.is_none()
        };

        match dispatch_generation(
            tx,
            &prompt_ids,
            vision_payload,
            req.max_tokens,
            slot,
            false,
            None,
            &mut on_tokens,
        ) {
            Ok(res) => {
                if matched_stop.is_none() {
                    let tail = decoder.finish(&meta.tokenizer);
                    if !tail.is_empty() {
                        let out = parser.push(&tail);
                        let _ = emit_out(stream, &mut stop_matcher, &mut matched_stop, out);
                    }
                    let fout = parser.finish();
                    let _ = emit_out(stream, &mut stop_matcher, &mut matched_stop, fout);
                    if matched_stop.is_none() {
                        // Take matcher out BEFORE emitting remainder so tail chars are never re-buffered (P1-09).
                        let rem = stop_matcher.take().map(|mut sm| sm.finish()).unwrap_or_default();
                        if !rem.is_empty() {
                            let _ = emit_out(
                                stream,
                                &mut stop_matcher,
                                &mut matched_stop,
                                StreamChunkOut {
                                    reasoning: None,
                                    content: Some(rem),
                                    tool_calls: Vec::new(),
                                },
                            );
                        }
                    }
                }
                let _ = close_open_block(stream, &mut open_block_idx, &mut open_block_kind);
                if !anthropic_tool_choice_satisfied(&prep.tool_choice, emitted_tools) {
                    let _ = write_sse_named_event(
                        stream,
                        "error",
                        &anthropic_error_json("api_error", "model did not emit a required tool_use block"),
                    );
                    return;
                }
                let stop_reason = if matched_stop.is_some() {
                    "stop_sequence"
                } else if emitted_tools > 0 && (res.hit_eos || parser.hit_stop_marker()) {
                    "tool_use"
                } else if res.hit_eos || parser.hit_stop_marker() {
                    "end_turn"
                } else {
                    "max_tokens"
                };
                let _ = write_sse_named_event(
                    stream,
                    "message_delta",
                    &json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": stop_reason,
                            "stop_sequence": matched_stop
                        },
                        "usage": {
                            "output_tokens": res.generated_tokens.len(),
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": res.cached_prompt_tokens
                        }
                    }),
                );
                let _ = write_sse_named_event(stream, "message_stop", &json!({"type": "message_stop"}));
            }
            Err(DispatchErr::Busy) => {
                let _ = write_sse_named_event(
                    stream,
                    "error",
                    &anthropic_error_json("overloaded_error", "server busy"),
                );
            }
            Err(e) => {
                if matched_stop.is_some() {
                    let _ = close_open_block(stream, &mut open_block_idx, &mut open_block_kind);
                    if !anthropic_tool_choice_satisfied(&prep.tool_choice, emitted_tools) {
                        let _ = write_sse_named_event(
                            stream,
                            "error",
                            &anthropic_error_json("api_error", "model did not emit a required tool_use block"),
                        );
                        return;
                    }
                    let _ = write_sse_named_event(
                        stream,
                        "message_delta",
                        &json!({
                            "type": "message_delta",
                            "delta": {
                                "stop_reason": "stop_sequence",
                                "stop_sequence": matched_stop
                            },
                            "usage": {
                                "output_tokens": streamed_token_count,
                                "cache_creation_input_tokens": 0,
                                "cache_read_input_tokens": 0
                            }
                        }),
                    );
                    let _ = write_sse_named_event(stream, "message_stop", &json!({"type": "message_stop"}));
                } else {
                    let _ = write_sse_named_event(
                        stream,
                        "error",
                        &anthropic_error_json("api_error", &e.to_string()),
                    );
                }
            }
        }
    } else {
        let mut noop = |_ids: &[u32]| true;
        match dispatch_generation(
            tx,
            &prompt_ids,
            vision_payload,
            req.max_tokens,
            slot,
            false,
            None,
            &mut noop,
        ) {
            Ok(res) => {
                let raw_text = meta.tokenizer.decode(&res.generated_tokens, false).unwrap_or_default();
                let mut matched_stop: Option<String> = None;
                let mut raw_for_parse = raw_text.clone();
                if !prep.stop_sequences.is_empty() {
                    let mut best: Option<(usize, String)> = None;
                    for s in &prep.stop_sequences {
                        if let Some(pos) = raw_text.find(s.as_str()) {
                            if best.as_ref().is_none_or(|(bp, _)| pos < *bp) {
                                best = Some((pos, s.clone()));
                            }
                        }
                    }
                    if let Some((pos, s)) = best {
                        raw_for_parse.truncate(pos);
                        matched_stop = Some(s);
                    }
                }
                let (rc, mut text, tcs) = crate::server::split_inkling_output_with_phase(
                    &raw_for_parse,
                    false,
                    prep.force_text_prefix,
                );
                if !prep.stop_sequences.is_empty() && matched_stop.is_none() {
                    let mut sm = StopMatcher::new(prep.stop_sequences.clone());
                    let (prefix, hit) = sm.push(&text);
                    if let Some(s) = hit {
                        text = prefix;
                        matched_stop = Some(s);
                    } else {
                        let rem = sm.finish();
                        text = format!("{prefix}{rem}");
                    }
                }
                let mut filtered_tcs: Vec<ParsedToolCall> = tcs
                    .into_iter()
                    .filter(|tc| tool_call_allowed_declared(&prep.tool_choice, &tc.name, prep.tools.as_deref()))
                    .collect();
                if prep.disable_parallel_tool_use && filtered_tcs.len() > 1 {
                    filtered_tcs.truncate(1);
                }
                if !anthropic_tool_choice_satisfied(&prep.tool_choice, filtered_tcs.len()) {
                    send_anthropic_error(
                        stream,
                        "422 Unprocessable Entity",
                        req_id,
                        cors_origin,
                        "api_error",
                        "model did not emit a required tool_use block",
                    );
                    return;
                }

                let mut content_blocks: Vec<Value> = Vec::new();
                if let Some(thinking_text) = rc {
                    if !thinking_text.is_empty() {
                        content_blocks.push(json!({
                            "type": "thinking",
                            "thinking": thinking_text,
                            "signature": ""
                        }));
                    }
                }
                if !text.is_empty() {
                    content_blocks.push(json!({
                        "type": "text",
                        "text": text
                    }));
                }
                let emitted_tools = filtered_tcs.len();
                for tc in filtered_tcs {
                    content_blocks.push(json!({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tool_input_object(&tc.arguments)
                    }));
                }

                let stopped = res.hit_eos || raw_text.contains("<|content_model_end_sampling|>");
                let stop_reason = if matched_stop.is_some() {
                    "stop_sequence"
                } else if emitted_tools > 0 && stopped {
                    "tool_use"
                } else if stopped {
                    "end_turn"
                } else {
                    "max_tokens"
                };
                let resp = json!({
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": req.model,
                    "content": content_blocks,
                    "stop_reason": stop_reason,
                    "stop_sequence": matched_stop,
                    "usage": {
                        "input_tokens": prompt_ids.len(),
                        "output_tokens": res.generated_tokens.len(),
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": res.cached_prompt_tokens
                    }
                });
                let _ = crate::server::send_json_with_headers(stream, "200 OK", &resp, req_id, cors_origin, true);
            }
            Err(DispatchErr::Busy) => {
                send_anthropic_error(stream, "529 Overloaded", req_id, cors_origin, "overloaded_error", "server busy");
            }
            Err(e) => {
                send_anthropic_error(stream, "500 Internal Server Error", req_id, cors_origin, "api_error", &e.to_string());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_system_blocks_tools_tool_use_and_tool_result() {
        let system = json!([{"type": "text", "text": "Be concise.", "cache_control": {"type": "ephemeral"}}]);
        let tools = vec![json!({
            "name": "lookup",
            "description": "Lookup key",
            "input_schema": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"]
            }
        })];
        let msgs = vec![
            json!({"role": "user", "content": "Find abc"}),
            json!({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "call lookup", "signature": "sig"},
                    {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"key": "abc"}}
                ]
            }),
            json!({
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "val_99"}
                ]
            }),
        ];
        let tc = json!({"type": "tool", "name": "lookup", "disable_parallel_tool_use": true});
        let thinking = json!({"type": "enabled", "budget_tokens": 2048});
        let stops = json!(["END"]);
        let prep = prepare_anthropic_request(
            Some(&system),
            &msgs,
            Some(&tools),
            Some(&tc),
            Some(&thinking),
            Some(&stops),
        )
        .expect("valid request");
        assert!(prep.disable_parallel_tool_use);
        assert_eq!(prep.tool_choice, AnthropicToolChoice::Tool("lookup".to_string()));
        assert_eq!(prep.effort, Some(ReasoningEffort::Medium));
        assert_eq!(prep.stop_sequences, vec!["END".to_string()]);
        assert_eq!(prep.messages[0].role, "system");
        assert_eq!(prep.messages[2].role, "assistant");
        assert_eq!(prep.messages[3].role, "tool");
        assert_eq!(prep.messages[3].tool_call_id.as_deref(), Some("toolu_1"));
    }

    #[test]
    fn rejects_invalid_tool_choice_and_non_object_tool_use_input() {
        let tools = vec![json!({"name": "a", "input_schema": {"type": "object"}})];
        assert!(parse_anthropic_tool_choice(Some(&json!({"type": "tool", "name": "missing"})), Some(&tools)).is_err());
        assert!(parse_anthropic_tool_choice(Some(&json!({"type": "any"})), None).is_err());
        let msgs = vec![json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "a", "input": ["bad"]}]
        })];
        assert!(prepare_anthropic_request(None, &msgs, Some(&tools), None, None, None).is_err());
    }

    #[test]
    fn error_envelope_matches_anthropic_schema() {
        let e = anthropic_error_json("invalid_request_error", "bad input");
        assert_eq!(e["type"], "error");
        assert_eq!(e["error"]["type"], "invalid_request_error");
        assert_eq!(e["error"]["message"], "bad input");
    }

    #[test]
    fn thinking_disabled_sets_none_effort_and_force_text() {
        let msgs = vec![json!({"role": "user", "content": "hi"})];
        let prep = prepare_anthropic_request(
            None,
            &msgs,
            None,
            None,
            Some(&json!({"type": "disabled"})),
            None,
        )
        .unwrap();
        assert_eq!(prep.effort, Some(ReasoningEffort::None));
        assert!(prep.force_text_prefix);
    }
}
