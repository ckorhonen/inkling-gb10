//! Exact `Inkling-2-Mini` chat template renderer and marker validator.
//!
//! Byte-for-byte parity with `~/Repos/inkling-posttrain/core/validate_markers.py`
//! and `inkling_engine`'s C++ `tokenizer.hpp`.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Canonical special token IDs from `Inkling-2-Mini` tiktoken/tokenizer.model.
pub mod special_tokens {
    pub const MESSAGE_USER: (&str, u32) = ("<|message_user|>", 200_000);
    pub const MESSAGE_MODEL: (&str, u32) = ("<|message_model|>", 200_001);
    pub const MESSAGE_SYSTEM: (&str, u32) = ("<|message_system|>", 200_002);
    pub const MESSAGE_TOOL: (&str, u32) = ("<|message_tool|>", 200_003);
    pub const CONTENT_TEXT: (&str, u32) = ("<|content_text|>", 200_004);
    pub const CONTENT_MODEL_END_SAMPLING: (&str, u32) = ("<|content_model_end_sampling|>", 200_006);
    pub const CONTENT_THINKING: (&str, u32) = ("<|content_thinking|>", 200_008);
    pub const END_MESSAGE: (&str, u32) = ("<|end_message|>", 200_010);
    pub const CONTENT_XML: (&str, u32) = ("<|content_xml|>", 200_024);
    pub const CONTENT_INVOKE_TOOL_JSON: (&str, u32) = ("<|content_invoke_tool_json|>", 200_049);
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
    Numeric(f64),
}

impl ReasoningEffort {
    pub fn from_str_level(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" => Self::None,
            "minimal" => Self::Minimal,
            "low" => Self::Low,
            "medium" => Self::Medium,
            "high" => Self::High,
            "xhigh" => Self::XHigh,
            "max" => Self::Max,
            other => other
                .parse::<f64>()
                .ok()
                .filter(|x| x.is_finite())
                .map(Self::Numeric)
                .unwrap_or(Self::High),
        }
    }

    pub fn as_number(self) -> f64 {
        let raw = match self {
            Self::None => 0.0,
            Self::Minimal => 0.1,
            Self::Low => 0.2,
            Self::Medium => 0.7,
            Self::High => 0.9,
            Self::XHigh | Self::Max => 0.99,
            Self::Numeric(v) => v,
        };
        raw.clamp(0.0, 0.99)
    }

    /// Matches Python `f"{num:g}"` with `"0"` for `0.0`.
    pub fn format_number(self) -> String {
        let num = self.as_number();
        if num == 0.0 {
            return "0".to_string();
        }
        // Standard Rust Display for small clean floats like 0.1, 0.2, 0.7, 0.9, 0.99 matches Python :g
        let s = format!("{}", num);
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolFunctionCall {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: Option<String>,
    pub function: ToolFunctionCall,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
}

/// Recursively sort all JSON object keys (exact mirror of `_sort_nested_keys` + `_json_compact_sorted`).
pub fn sort_json_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&String, &Value> = map.iter().collect();
            let mut out = serde_json::Map::new();
            for (k, v) in sorted {
                out.insert(k.clone(), sort_json_value(v));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sort_json_value).collect()),
        other => other.clone(),
    }
}

pub fn json_compact_sorted(val: &Value) -> String {
    let sorted = sort_json_value(val);
    serde_json::to_string(&sorted).expect("serde_json serialization of Value cannot fail")
}

fn role_token(role: &str) -> &'static str {
    match role {
        "user" => "<|message_user|>",
        "assistant" => "<|message_model|>",
        "system" | "developer" => "<|message_system|>",
        "tool" => "<|message_tool|>",
        _ => "<|message_user|>",
    }
}

/// Validate that every assistant `tool_calls[].function.arguments` entry is either a JSON object
/// or a JSON string whose parsed value is a JSON object.
/// Leaves `render_chat_template` byte-identical for valid inputs while allowing HTTP handlers to
/// fail loudly with HTTP 400 instead of silently collapsing malformed arguments to `{}`.
pub fn validate_assistant_tool_call_arguments(messages: &[ChatMessage]) -> Result<(), String> {
    for (msg_idx, m) in messages.iter().enumerate() {
        if m.role != "assistant" {
            continue;
        }
        let Some(tcs) = &m.tool_calls else {
            continue;
        };
        for (tc_idx, tc) in tcs.iter().enumerate() {
            match &tc.function.arguments {
                Value::Object(_) => {}
                Value::String(s) => {
                    let parsed = serde_json::from_str::<Value>(s.trim()).map_err(|e| {
                        format!(
                            "messages[{msg_idx}].tool_calls[{tc_idx}].function.arguments ({}) is not valid JSON: {e}",
                            tc.function.name
                        )
                    })?;
                    if !parsed.is_object() {
                        return Err(format!(
                            "messages[{msg_idx}].tool_calls[{tc_idx}].function.arguments ({}) must decode to a JSON object",
                            tc.function.name
                        ));
                    }
                }
                other => {
                    return Err(format!(
                        "messages[{msg_idx}].tool_calls[{tc_idx}].function.arguments ({}) must be a JSON object or JSON object string, got {}",
                        tc.function.name,
                        match other {
                            Value::Null => "null",
                            Value::Bool(_) => "boolean",
                            Value::Number(_) => "number",
                            Value::Array(_) => "array",
                            _ => "unexpected value",
                        }
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Exact Rust mirror of `render_inkling_engine_chat_template` in `validate_markers.py`.
pub fn render_chat_template(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    reasoning_effort: Option<ReasoningEffort>,
    add_generation_prompt: bool,
) -> String {
    let mut parts = String::with_capacity(512);
    let effort = reasoning_effort.unwrap_or(ReasoningEffort::High);

    let emit_effort = |buf: &mut String| {
        buf.push_str("<|message_system|><|content_text|>Thinking effort level: ");
        buf.push_str(&effort.format_number());
        buf.push_str("<|end_message|>");
    };

    // 1. Tool declarations
    if let Some(tool_list) = tools {
        if !tool_list.is_empty() {
            let mut specs = Vec::with_capacity(tool_list.len());
            for tool in tool_list {
                let fn_obj = tool.get("function").unwrap_or(tool);
                let desc = fn_obj
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let name = fn_obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let params = match fn_obj.get("parameters") {
                    Some(Value::Object(m)) => Value::Object(m.clone()),
                    _ => Value::Object(serde_json::Map::new()),
                };
                let ttype = tool
                    .get("type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("function");

                let mut spec = serde_json::Map::new();
                spec.insert("description".to_string(), Value::String(desc.to_string()));
                spec.insert("name".to_string(), Value::String(name.to_string()));
                spec.insert("parameters".to_string(), params);
                spec.insert("type".to_string(), Value::String(ttype.to_string()));
                specs.push(Value::Object(spec));
            }
            parts.push_str("<|message_system|>tool_declare<|content_xml|>");
            parts.push_str(&json_compact_sorted(&Value::Array(specs)));
            parts.push_str("<|end_message|>");
        }
    }

    // 2. Messages
    let mut effort_emitted = false;
    for m in messages {
        let role = if m.role == "developer" {
            "system"
        } else {
            m.role.as_str()
        };
        if !effort_emitted && role != "system" {
            emit_effort(&mut parts);
            effort_emitted = true;
        }

        let mut rtok = role_token(role).to_string();
        if role == "tool" {
            if let Some(name) = m.name.as_deref().filter(|s| !s.is_empty()) {
                rtok.push_str(name);
            } else if let Some(tcid) = m.tool_call_id.as_deref() {
                'search: for prev in messages {
                    if prev.role == "assistant" {
                        if let Some(tcs) = &prev.tool_calls {
                            for tc in tcs {
                                if tc.id.as_deref() == Some(tcid) {
                                    rtok.push_str(&tc.function.name);
                                    break 'search;
                                }
                            }
                        }
                    }
                }
            }
        } else if role == "assistant" {
            if let Some(name) = m.name.as_deref().filter(|s| !s.is_empty()) {
                rtok.push_str(name);
            }
        }

        let has_rc = role == "assistant"
            && m.reasoning_content
                .as_deref()
                .map(|s| !s.is_empty())
                .unwrap_or(false);
        let has_tcs = role == "assistant"
            && m.tool_calls
                .as_ref()
                .map(|v| !v.is_empty())
                .unwrap_or(false);

        if has_rc {
            let rc = m.reasoning_content.as_deref().unwrap();
            parts.push_str(&rtok);
            parts.push_str("<|content_thinking|>");
            parts.push_str(rc);
            parts.push_str("<|end_message|>");
        }

        if let Some(content) = &m.content {
            match content {
                Value::String(s) => {
                    if !s.is_empty() || !(role == "assistant" && (has_tcs || has_rc)) {
                        parts.push_str(&rtok);
                        parts.push_str("<|content_text|>");
                        parts.push_str(s);
                        parts.push_str("<|end_message|>");
                    }
                }
                Value::Array(arr) => {
                    for part in arr {
                        match part {
                            Value::String(s) => {
                                parts.push_str(&rtok);
                                parts.push_str("<|content_text|>");
                                parts.push_str(s);
                                parts.push_str("<|end_message|>");
                            }
                            Value::Object(obj) => {
                                let ptype = obj
                                    .get("type")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("text");
                                if ptype == "text" || ptype == "input_text" {
                                    let txt = obj
                                        .get("text")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("");
                                    parts.push_str(&rtok);
                                    parts.push_str("<|content_text|>");
                                    parts.push_str(txt);
                                    parts.push_str("<|end_message|>");
                                } else if ptype == "image"
                                    || ptype == "input_image"
                                    || ptype == "image_url"
                                {
                                    parts.push_str(&rtok);
                                    parts.push_str(
                                        "<|content_image|><|unused_200054|><|end_message|>",
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }

        if has_tcs {
            for tc in m.tool_calls.as_ref().unwrap() {
                let fn_name = &tc.function.name;
                let parsed_args: Value = match &tc.function.arguments {
                    Value::String(s) => match serde_json::from_str::<Value>(s) {
                        Ok(v) if v.is_object() => v,
                        Ok(_) => {
                            eprintln!(
                                "[TEMPLATE] warning: assistant tool_call '{}' arguments string is not a JSON object; falling back to {{}}",
                                fn_name
                            );
                            Value::Object(serde_json::Map::new())
                        }
                        Err(err) => {
                            eprintln!(
                                "[TEMPLATE] warning: assistant tool_call '{}' has malformed JSON arguments ({}); falling back to {{}}",
                                fn_name, err
                            );
                            Value::Object(serde_json::Map::new())
                        }
                    },
                    Value::Object(o) => Value::Object(o.clone()),
                    _ => {
                        eprintln!(
                            "[TEMPLATE] warning: assistant tool_call '{}' arguments is not an object or JSON string; falling back to {{}}",
                            fn_name
                        );
                        Value::Object(serde_json::Map::new())
                    }
                };
                // Exact C++ key order: {"name":...,"args":{...}}
                let name_json = serde_json::to_string(fn_name).unwrap();
                let args_json = json_compact_sorted(&parsed_args);
                parts.push_str("<|message_model|>");
                parts.push_str(fn_name);
                parts.push_str("<|content_invoke_tool_json|>{\"name\":");
                parts.push_str(&name_json);
                parts.push_str(",\"args\":");
                parts.push_str(&args_json);
                parts.push_str("}<|end_message|>");
            }
        }

        if role == "assistant" {
            parts.push_str("<|content_model_end_sampling|>");
        }
    }

    if !effort_emitted {
        emit_effort(&mut parts);
    }

    if add_generation_prompt {
        parts.push_str("<|message_model|>");
    }

    parts
}

/// Validate a rendered `Inkling-2-Mini` trajectory for marker integrity.
/// Mirrors `validate_rendered_trajectory` in `validate_markers.py`.
pub fn validate_rendered_trajectory(
    rendered: &str,
    expected_assistant_turns: Option<usize>,
) -> Vec<String> {
    let mut errors = Vec::new();
    if rendered.contains("<think>") || rendered.contains("</think>") {
        errors.push("foreign <think>/</think> tag detected in Inkling-2-Mini trajectory".to_string());
    }

    // Check balanced <|content_thinking|>...<|end_message|> blocks with no nested markers
    let mut rest = rendered;
    let mut idx = 0usize;
    while let Some(open_pos) = rest.find("<|content_thinking|>") {
        let after_open = &rest[open_pos + "<|content_thinking|>".len()..];
        match after_open.find("<|end_message|>") {
            None => {
                errors.push(format!("unclosed <|content_thinking|> block #{}", idx));
                break;
            }
            Some(close_pos) => {
                let body = &after_open[..close_pos];
                if body.contains("<|content_thinking|>")
                    || body.contains("<|content_model_end_sampling|>")
                {
                    errors.push(format!(
                        "nested/unterminated marker inside thinking block #{}",
                        idx
                    ));
                }
                rest = &after_open[close_pos + "<|end_message|>".len()..];
                idx += 1;
            }
        }
    }

    // Check EOS count
    let eos_count = rendered.matches("<|content_model_end_sampling|>").count();
    match expected_assistant_turns {
        Some(exp) if eos_count != exp => {
            errors.push(format!(
                "EOS count mismatch: got {}, expected {}",
                eos_count, exp
            ));
        }
        None if eos_count == 0 => {
            errors.push("missing assistant EOS <|content_model_end_sampling|>".to_string());
        }
        _ => {}
    }

    errors
}

/// Token-ID level state machine validator mirroring `validate_packed_sample`.
pub fn validate_token_stream(input_ids: &[u32], assistant_masks: &[u8], require_eos: bool) -> Vec<String> {
    if input_ids.len() != assistant_masks.len() {
        return vec![format!(
            "length mismatch: input_ids={} vs assistant_masks={}",
            input_ids.len(),
            assistant_masks.len()
        )];
    }
    if input_ids.is_empty() {
        return vec!["empty input_ids".to_string()];
    }

    let mut errors = Vec::new();
    let mut role: u8 = 0; // 0=none, 1=sys, 2=usr, 3=tool, 4=assistant
    let mut in_thinking = false;
    let mut eos_masked = 0usize;
    let mut asst_toks = 0usize;

    for (pos, (&tid, &mask)) in input_ids.iter().zip(assistant_masks.iter()).enumerate() {
        if mask == 1 {
            asst_toks += 1;
        }
        match tid {
            x if x == special_tokens::MESSAGE_SYSTEM.1 => role = 1,
            x if x == special_tokens::MESSAGE_USER.1 => role = 2,
            x if x == special_tokens::MESSAGE_TOOL.1 => role = 3,
            x if x == special_tokens::MESSAGE_MODEL.1 => role = 4,
            _ => {}
        }
        if mask == 1 && (role == 1 || role == 2 || role == 3) {
            errors.push(format!("non-assistant token leaked into mask at pos={}", pos));
            break;
        }
        if tid == special_tokens::CONTENT_THINKING.1 {
            if in_thinking {
                errors.push(format!("nested <|content_thinking|> at pos={}", pos));
                break;
            }
            in_thinking = true;
        } else if tid == special_tokens::END_MESSAGE.1 {
            in_thinking = false;
        } else if tid == special_tokens::CONTENT_MODEL_END_SAMPLING.1 {
            if in_thinking {
                errors.push(format!("EOS reached inside unclosed thinking at pos={}", pos));
                break;
            }
            if mask == 1 {
                eos_masked += 1;
            }
        }
    }

    if asst_toks == 0 {
        errors.push("zero assistant loss tokens".to_string());
    }
    if in_thinking {
        errors.push("unclosed <|content_thinking|> at end of sequence".to_string());
    }
    if require_eos && eos_masked == 0 {
        errors.push("missing masked assistant EOS 200006".to_string());
    }
    errors
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn renders_exact_inkling_tool_and_thinking_trajectory() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some(json!("Weather in Boston?")),
                name: None,
                tool_call_id: None,
                reasoning_content: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some(json!("")),
                name: None,
                tool_call_id: None,
                reasoning_content: Some("Need to call get_weather.".into()),
                tool_calls: Some(vec![ToolCall {
                    id: Some("call_1".into()),
                    function: ToolFunctionCall {
                        name: "get_weather".into(),
                        arguments: json!({"z": 1, "a": {"d": 2, "b": 3}}),
                    },
                }]),
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(json!("{\"temp_f\": 38}")),
                name: None,
                tool_call_id: Some("call_1".into()),
                reasoning_content: None,
                tool_calls: None,
            },
        ];

        let rendered = render_chat_template(&msgs, Some(&tools), Some(ReasoningEffort::High), false);
        assert!(rendered.contains("Thinking effort level: 0.9<|end_message|>"));
        assert!(rendered.contains("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"a\":{\"b\":3,\"d\":2},\"z\":1}}<|end_message|>"));
        assert!(rendered.contains("<|message_tool|>get_weather<|content_text|>{\"temp_f\": 38}<|end_message|>"));
        assert!(validate_rendered_trajectory(&rendered, Some(1)).is_empty());
    }

    #[test]
    fn validates_assistant_tool_call_arguments() {
        let mk = |args: Value| {
            vec![ChatMessage {
                role: "assistant".into(),
                content: None,
                name: None,
                tool_call_id: None,
                reasoning_content: None,
                tool_calls: Some(vec![ToolCall {
                    id: Some("call_1".into()),
                    function: ToolFunctionCall {
                        name: "lookup".into(),
                        arguments: args,
                    },
                }]),
            }]
        };
        assert!(validate_assistant_tool_call_arguments(&mk(json!({"k": "v"}))).is_ok());
        assert!(validate_assistant_tool_call_arguments(&mk(json!("{\"k\":\"v\"}"))).is_ok());
        assert!(validate_assistant_tool_call_arguments(&mk(json!("{bad"))).is_err());
        assert!(validate_assistant_tool_call_arguments(&mk(json!("[1,2]"))).is_err());
        assert!(validate_assistant_tool_call_arguments(&mk(json!(null))).is_err());
    }
}
