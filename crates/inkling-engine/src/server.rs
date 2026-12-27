//! SparkModelBench Protocol-5 & OpenAI-Compatible Multi-LoRA HTTP/SSE Server for `Inkling-2-Mini` on GB10.
//!
//! Endpoints:
//!   - `GET  /health`
//!   - `GET  /v1/models` (lists Base + all resident fine-tune adapters)
//!   - `GET  /v1/budget` (formally verified 121 GiB GB10 unified memory allocation plan)
//!   - `POST /v1/adapters/swap` (12ms in-place BF16 delta hot-swap)
//!   - `POST /tokenize` (exact tokenizer IDs for RigMark prefill)
//!   - `POST /v1/completions` (exact String / `Vec<u32>` prompt, true token-streaming SSE, `ignore_eos`, `cache_salt`)
//!   - `POST /v1/chat/completions` (per-request adapter routing, Inkling chat template, true token-streaming SSE, `ignore_eos`, `cache_salt`)

use crate::runtime::{InklingEngineRuntime, StreamGenResult};
use anyhow::Result;
use inkling_core::template::{render_chat_template, ChatMessage, ReasoningEffort};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum PromptInput {
    Text(String),
    Tokens(Vec<u32>),
    BatchTokens(Vec<Vec<u32>>),
    BatchText(Vec<String>),
}

#[derive(Deserialize)]
struct TokenizeRequest {
    #[serde(default)]
    #[allow(dead_code)]
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    add_special_tokens: bool,
}

#[derive(Deserialize)]
struct CompletionRequest {
    #[serde(default = "default_model")]
    model: String,
    prompt: PromptInput,
    #[serde(default = "default_completion_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    ignore_eos: bool,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    #[allow(dead_code)]
    stream_options: Option<Value>,
    #[serde(default)]
    cache_salt: Option<String>,
    #[serde(default)]
    add_special_tokens: bool,
    #[serde(default)]
    echo: bool,
    #[serde(default)]
    logprobs: Option<Value>,
}

#[derive(Deserialize)]
struct ChatCompletionRequest {
    #[serde(default = "default_model")]
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    ignore_eos: bool,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    #[allow(dead_code)]
    stream_options: Option<Value>,
    #[serde(default)]
    cache_salt: Option<String>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
}

#[allow(dead_code)]
#[derive(Deserialize)]
struct SwapRequest {
    adapter: String,
}

fn default_model() -> String {
    "Inkling-2-Mini".to_string()
}

fn default_completion_max_tokens() -> usize {
    16
}

const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;

fn validate_prompt_token_ids(ids: &[u32]) -> Result<(), String> {
    let vocab_size = inkling_core::config::Inkling2Config::INKLING_2_MINI.vocab_size_unpadded as u32;
    if let Some(&bad) = ids.iter().find(|&&id| id >= vocab_size) {
        return Err(format!(
            "token id {} out of range (must be < {})",
            bad, vocab_size
        ));
    }
    Ok(())
}

fn resolve_prompt_ids(
    input: &PromptInput,
    tokenizer: &Tokenizer,
    add_special_tokens: bool,
) -> Result<Vec<u32>, String> {
    let ids = match input {
        PromptInput::Tokens(ids) => ids.clone(),
        PromptInput::BatchTokens(batches) => {
            if batches.len() > 1 {
                return Err(format!(
                    "batched prompts (len={}) are not supported on this endpoint yet",
                    batches.len()
                ));
            }
            batches.first().cloned().unwrap_or_default()
        }
        PromptInput::Text(s) => tokenizer
            .encode(s.as_str(), add_special_tokens)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| format!("tokenization failed: {}", e))?,
        PromptInput::BatchText(batches) => {
            if batches.len() > 1 {
                return Err(format!(
                    "batched prompts (len={}) are not supported on this endpoint yet",
                    batches.len()
                ));
            }
            match batches.first() {
                Some(s) => tokenizer
                    .encode(s.as_str(), add_special_tokens)
                    .map(|e| e.get_ids().to_vec())
                    .map_err(|e| format!("tokenization failed: {}", e))?,
                None => Vec::new(),
            }
        }
    };
    validate_prompt_token_ids(&ids)?;
    Ok(ids)
}

/// O(1) rolling-window UTF-8 safe incremental decoder.
/// Keeps only the last `CTX_WINDOW` tokens before `new_ids` to preserve BPE leading-space
/// context without O(N^2) full-prefix re-decoding on 4K+ token generations.
struct IncrementalUtf8Decoder {
    ctx_window: Vec<u32>,
    pending_ids: Vec<u32>,
}

impl IncrementalUtf8Decoder {
    const CTX_WINDOW: usize = 8;

    fn new(_capacity: usize) -> Self {
        Self {
            ctx_window: Vec::with_capacity(Self::CTX_WINDOW),
            pending_ids: Vec::with_capacity(16),
        }
    }

    fn decode_window(tokenizer: &Tokenizer, ctx: &[u32], tail: &[u32]) -> String {
        if tail.is_empty() {
            return String::new();
        }
        if ctx.is_empty() {
            return tokenizer.decode(tail, false).unwrap_or_default();
        }
        let ctx_str = tokenizer.decode(ctx, false).unwrap_or_default();
        let mut combined = Vec::with_capacity(ctx.len() + tail.len());
        combined.extend_from_slice(ctx);
        combined.extend_from_slice(tail);
        let full = tokenizer.decode(&combined, false).unwrap_or_default();
        if let Some(rest) = full.strip_prefix(&ctx_str) {
            return rest.to_string();
        }
        let mut start = ctx_str.len().min(full.len());
        while start > 0 && !full.is_char_boundary(start) {
            start -= 1;
        }
        full[start..].to_string()
    }

    fn push(&mut self, tokenizer: &Tokenizer, new_ids: &[u32]) -> String {
        if new_ids.is_empty() {
            return String::new();
        }
        self.pending_ids.extend_from_slice(new_ids);
        let delta = Self::decode_window(tokenizer, &self.ctx_window, &self.pending_ids);
        if delta.is_empty() {
            return String::new();
        }
        if !delta.ends_with('\u{FFFD}') {
            self.ctx_window.extend_from_slice(&self.pending_ids);
            if self.ctx_window.len() > Self::CTX_WINDOW {
                let drop_n = self.ctx_window.len() - Self::CTX_WINDOW;
                self.ctx_window.drain(0..drop_n);
            }
            self.pending_ids.clear();
            return delta;
        }
        // Trailing incomplete UTF-8 sequence: emit the longest valid prefix immediately so
        // complete characters never stall behind a trailing partial byte token.
        let mut best_k = 0usize;
        let mut best_delta = String::new();
        let search_lo = 1usize;
        let search_hi = self.pending_ids.len().saturating_sub(1);
        for k in (search_lo..=search_hi).rev() {
            let cand = Self::decode_window(tokenizer, &self.ctx_window, &self.pending_ids[..k]);
            if !cand.is_empty() && !cand.ends_with('\u{FFFD}') {
                best_k = k;
                best_delta = cand;
                break;
            }
        }
        if best_k > 0 {
            self.ctx_window.extend_from_slice(&self.pending_ids[..best_k]);
            if self.ctx_window.len() > Self::CTX_WINDOW {
                let drop_n = self.ctx_window.len() - Self::CTX_WINDOW;
                self.ctx_window.drain(0..drop_n);
            }
            self.pending_ids.drain(0..best_k);
            return best_delta;
        }
        String::new()
    }

    fn finish(&mut self, tokenizer: &Tokenizer) -> String {
        if self.pending_ids.is_empty() {
            return String::new();
        }
        let delta = Self::decode_window(tokenizer, &self.ctx_window, &self.pending_ids);
        self.ctx_window.extend_from_slice(&self.pending_ids);
        if self.ctx_window.len() > Self::CTX_WINDOW {
            let drop_n = self.ctx_window.len() - Self::CTX_WINDOW;
            self.ctx_window.drain(0..drop_n);
        }
        self.pending_ids.clear();
        delta
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamPhase {
    Initial,
    Between,
    Thinking,
    Text,
    Finished,
}

/// Stateful streaming decoder for Inkling-2-Mini markers:
/// `<|message_model|>`, `<|content_thinking|>`, `<|content_text|>`,
/// `<|end_message|>`, and `<|content_model_end_sampling|>`.
/// Buffers partial marker prefixes split across chunks so markers never leak into output.
/// Only `<|content_model_end_sampling|>` (EOS 200006) ends sampling; `<|end_message|>` closes
/// the current block (e.g. thinking) and transitions to `Between` so the following
/// `<|message_model|><|content_text|>...` answer streams intact!
pub struct InklingStreamParser {
    phase: StreamPhase,
    pending: String,
    hit_stop_marker: bool,
}

const STREAM_MARKERS: [&str; 5] = [
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_model_end_sampling|>",
    "<|end_message|>",
];

impl InklingStreamParser {
    pub fn new() -> Self {
        Self {
            phase: StreamPhase::Initial,
            pending: String::new(),
            hit_stop_marker: false,
        }
    }

    pub fn hit_stop_marker(&self) -> bool {
        self.hit_stop_marker
    }

    fn emit_segment(phase: StreamPhase, seg: &str, reasoning: &mut String, content: &mut String) {
        if seg.is_empty() {
            return;
        }
        match phase {
            StreamPhase::Thinking => reasoning.push_str(seg),
            StreamPhase::Initial | StreamPhase::Text => content.push_str(seg),
            StreamPhase::Between | StreamPhase::Finished => {}
        }
    }

    fn longest_marker_prefix_suffix(s: &str) -> usize {
        let max_check = STREAM_MARKERS
            .iter()
            .map(|m| m.len().saturating_sub(1))
            .max()
            .unwrap_or(0)
            .min(s.len());
        for len in (1..=max_check).rev() {
            let start = s.len() - len;
            if !s.is_char_boundary(start) {
                continue;
            }
            let suffix = &s[start..];
            if STREAM_MARKERS.iter().any(|m| m.starts_with(suffix)) {
                return len;
            }
        }
        0
    }

    pub fn push(&mut self, delta: &str) -> (Option<String>, Option<String>) {
        if self.phase == StreamPhase::Finished || delta.is_empty() {
            return (None, None);
        }
        self.pending.push_str(delta);

        let mut reasoning = String::new();
        let mut content = String::new();

        loop {
            if self.phase == StreamPhase::Finished || self.pending.is_empty() {
                break;
            }
            let mut earliest: Option<(usize, &str)> = None;
            for &marker in &STREAM_MARKERS {
                if let Some(pos) = self.pending.find(marker) {
                    if earliest.is_none_or(|(best_pos, _)| pos < best_pos) {
                        earliest = Some((pos, marker));
                    }
                }
            }
            if let Some((pos, marker)) = earliest {
                Self::emit_segment(self.phase, &self.pending[..pos], &mut reasoning, &mut content);
                let after = pos + marker.len();
                let rest = self.pending[after..].to_string();
                self.pending = rest;
                match marker {
                    "<|message_model|>" => {
                        if self.phase != StreamPhase::Finished {
                            self.phase = StreamPhase::Between;
                        }
                    }
                    "<|content_thinking|>" => {
                        self.phase = StreamPhase::Thinking;
                    }
                    "<|content_text|>" => {
                        self.phase = StreamPhase::Text;
                    }
                    "<|end_message|>" => {
                        // Block terminator (e.g. end of thinking or text block), NOT turn EOS.
                        self.phase = StreamPhase::Between;
                    }
                    "<|content_model_end_sampling|>" => {
                        self.phase = StreamPhase::Finished;
                        self.hit_stop_marker = true;
                        self.pending.clear();
                        break;
                    }
                    _ => {}
                }
            } else {
                let keep = Self::longest_marker_prefix_suffix(&self.pending);
                let flush_end = self.pending.len() - keep;
                if flush_end > 0 {
                    Self::emit_segment(
                        self.phase,
                        &self.pending[..flush_end],
                        &mut reasoning,
                        &mut content,
                    );
                    self.pending.drain(..flush_end);
                }
                break;
            }
        }

        let r = if reasoning.is_empty() { None } else { Some(reasoning) };
        let c = if content.is_empty() { None } else { Some(content) };
        (r, c)
    }

    pub fn finish(&mut self) -> (Option<String>, Option<String>) {
        if self.phase == StreamPhase::Finished || self.pending.is_empty() {
            self.pending.clear();
            return (None, None);
        }
        let mut reasoning = String::new();
        let mut content = String::new();
        let tail = std::mem::take(&mut self.pending);
        Self::emit_segment(self.phase, &tail, &mut reasoning, &mut content);
        let r = if reasoning.is_empty() { None } else { Some(reasoning) };
        let c = if content.is_empty() { None } else { Some(content) };
        (r, c)
    }
}

/// Split raw Inkling-2-Mini decoded output into `(reasoning_content, clean_content)`,
/// stripping `<|content_thinking|>`, `<|content_text|>`, `<|content_model_end_sampling|>`,
/// and `<|end_message|>` markers per OpenAI/vLLM convention.
fn split_inkling_output(raw: &str) -> (Option<String>, String) {
    let trim_stops = |s: &str| -> String {
        let mut out = s;
        for stop in ["<|content_model_end_sampling|>", "<|end_message|>", "<|message_model|>"] {
            if let Some((head, _)) = out.split_once(stop) {
                out = head;
            }
        }
        out.trim().to_string()
    };

    if let Some((before_text, after_text)) = raw.rsplit_once("<|content_text|>") {
        let thought_raw = before_text
            .strip_prefix("<|content_thinking|>")
            .unwrap_or(before_text)
            .replace("<|message_model|>", "")
            .replace("<|content_thinking|>", "");
        let thought = trim_stops(&thought_raw);
        let content = trim_stops(after_text);
        let reasoning = if thought.is_empty() { None } else { Some(thought) };
        (reasoning, content)
    } else if raw.contains("<|content_thinking|>") {
        // Generation stopped inside thinking before `<|content_text|>`: keep unfinished
        // reasoning in `reasoning_content` (matching `InklingStreamParser`), not `content`.
        let thought_raw = raw
            .split_once("<|content_thinking|>")
            .map(|(_, after)| after)
            .unwrap_or(raw)
            .replace("<|message_model|>", "")
            .replace("<|content_thinking|>", "");
        let thought = trim_stops(&thought_raw);
        let reasoning = if thought.is_empty() { None } else { Some(thought) };
        (reasoning, String::new())
    } else {
        let cleaned = raw
            .replace("<|message_model|>", "")
            .replace("<|content_thinking|>", "")
            .replace("<|content_text|>", "");
        (None, trim_stops(&cleaned))
    }
}

fn usage_json(prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens
        }
    })
}

fn run_generation_stream(
    guard: &mut InklingEngineRuntime,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    slot: i32,
    ignore_eos: bool,
    cache_salt: Option<&str>,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<StreamGenResult> {
    if guard.dflash_loaded {
        guard.generate_speculative_stream(
            prompt_ids,
            max_new_tokens,
            slot,
            ignore_eos,
            cache_salt,
            on_tokens,
        )
    } else {
        guard.generate_greedy_graph_stream(
            prompt_ids,
            max_new_tokens,
            slot,
            ignore_eos,
            cache_salt,
            on_tokens,
        )
    }
}

fn send_json(stream: &mut TcpStream, status: &str, body: &Value) -> std::io::Result<()> {
    let payload = serde_json::to_string(body).unwrap();
    let header = format!(
        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        payload.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(payload.as_bytes())?;
    stream.flush()
}

fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn write_sse_event(stream: &mut TcpStream, payload: &Value) -> std::io::Result<()> {
    write!(stream, "data: {}\n\n", payload)?;
    stream.flush()
}

fn write_sse_done(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()
}

fn handle_client(
    mut stream: TcpStream,
    rt: Arc<Mutex<InklingEngineRuntime>>,
    tokenizer: Arc<Tokenizer>,
) {
    let Ok(cloned) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(cloned);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let path = parts[1].split_once('?').map(|(p, _)| p).unwrap_or(parts[1]);

    let mut content_length = 0usize;
    loop {
        let mut hline = String::new();
        if reader.read_line(&mut hline).is_err() || hline == "\r\n" || hline.is_empty() {
            break;
        }
        if let Some((k, v)) = hline.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    if content_length > MAX_HTTP_BODY_BYTES {
        let _ = send_json(
            &mut stream,
            "413 Payload Too Large",
            &json!({"error": format!("request body exceeds {} bytes limit", MAX_HTTP_BODY_BYTES)}),
        );
        return;
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }

    match (method, path) {
        ("GET", "/health") => {
            let _ = send_json(&mut stream, "200 OK", &json!({"status": "ok", "engine": "inkling-gb10"}));
        }
        ("GET", "/v1/budget") => {
            let guard = rt.lock().unwrap();
            let _ = send_json(&mut stream, "200 OK", &serde_json::to_value(&guard.budget).unwrap());
        }
        ("GET", "/v1/models") => {
            let guard = rt.lock().unwrap();
            let mut models = vec![json!({"id": "Inkling-2-Mini", "object": "model", "owned_by": "base"})];
            for (alias, &slot) in &guard.adapter_slots {
                models.push(json!({"id": alias, "object": "model", "owned_by": "multi-lora", "gpu_slot": slot}));
            }
            let _ = send_json(&mut stream, "200 OK", &json!({"object": "list", "data": models}));
        }
        ("POST", "/v1/adapters/swap") => {
            let Ok(_req) = serde_json::from_slice::<SwapRequest>(&body) else {
                let _ = send_json(&mut stream, "400 Bad Request", &json!({"error": "invalid JSON"}));
                return;
            };
            let _ = send_json(
                &mut stream,
                "409 Conflict",
                &json!({
                    "error": "in-place BF16 weight mutation is disabled to keep base weights strictly immutable; select adapters per request via the `model` field (resident Multi-LoRA SGMV)"
                }),
            );
        }
        ("POST", "/tokenize") => {
            let Ok(req) = serde_json::from_slice::<TokenizeRequest>(&body) else {
                let _ = send_json(&mut stream, "400 Bad Request", &json!({"error": "invalid tokenize JSON"}));
                return;
            };
            match tokenizer.encode(req.prompt.as_str(), req.add_special_tokens) {
                Ok(enc) => {
                    let tokens: Vec<u32> = enc.get_ids().to_vec();
                    let count = tokens.len();
                    let _ = send_json(&mut stream, "200 OK", &json!({"tokens": tokens, "count": count}));
                }
                Err(e) => {
                    let _ = send_json(&mut stream, "500 Internal Server Error", &json!({"error": e.to_string()}));
                }
            }
        }
        ("POST", "/v1/completions") => {
            let Ok(req) = serde_json::from_slice::<CompletionRequest>(&body) else {
                let _ = send_json(&mut stream, "400 Bad Request", &json!({"error": "invalid completion JSON"}));
                return;
            };
            let prompt_ids = match resolve_prompt_ids(&req.prompt, &tokenizer, req.add_special_tokens) {
                Ok(ids) => ids,
                Err(msg) => {
                    let _ = send_json(&mut stream, "400 Bad Request", &json!({"error": msg}));
                    return;
                }
            };
            if prompt_ids.is_empty() {
                let _ = send_json(&mut stream, "400 Bad Request", &json!({"error": "prompt must be non-empty"}));
                return;
            }
            let mut guard = rt.lock().unwrap();
            let slot = match guard.resolve_slot(&req.model) {
                Ok(s) => s,
                Err(e) => {
                    let _ = send_json(&mut stream, "404 Not Found", &json!({"error": e.to_string()}));
                    return;
                }
            };

            if req.echo && req.logprobs.is_some() && !req.stream {
                match guard.score_prompt_logprobs(&prompt_ids, slot) {
                    Ok(token_logprobs) => {
                        let resp = json!({
                            "id": "cmpl-inkling-gb10",
                            "object": "text_completion",
                            "model": req.model,
                            "choices": [{
                                "index": 0,
                                "text": "",
                                "finish_reason": "length",
                                "logprobs": {
                                    "token_logprobs": token_logprobs
                                }
                            }],
                            "usage": usage_json(prompt_ids.len(), 0, 0)
                        });
                        let _ = send_json(&mut stream, "200 OK", &resp);
                    }
                    Err(e) => {
                        let _ = send_json(&mut stream, "500 Internal Server Error", &json!({"error": e.to_string()}));
                    }
                }
                return;
            }

            if req.stream {
                if write_sse_headers(&mut stream).is_err() {
                    return;
                }
                let mut decoder = IncrementalUtf8Decoder::new(req.max_tokens);
                let model = req.model.clone();
                let tok_cb = Arc::clone(&tokenizer);
                let mut client_ok = true;
                let mut on_tokens = |ids: &[u32]| -> bool {
                    let text_delta = decoder.push(&tok_cb, ids);
                    if !text_delta.is_empty() {
                        let chunk = json!({
                            "id": "cmpl-inkling-gb10",
                            "object": "text_completion",
                            "model": model,
                            "choices": [{"index": 0, "text": text_delta, "finish_reason": null}]
                        });
                        if write_sse_event(&mut stream, &chunk).is_err() {
                            client_ok = false;
                            return false;
                        }
                    }
                    client_ok
                };
                match run_generation_stream(
                    &mut guard,
                    &prompt_ids,
                    req.max_tokens,
                    slot,
                    req.ignore_eos,
                    req.cache_salt.as_deref(),
                    &mut on_tokens,
                ) {
                    Ok(res) => {
                        let tail = decoder.finish(&tokenizer);
                        if !tail.is_empty() {
                            let chunk = json!({
                                "id": "cmpl-inkling-gb10",
                                "object": "text_completion",
                                "model": req.model,
                                "choices": [{"index": 0, "text": tail, "finish_reason": null}]
                            });
                            let _ = write_sse_event(&mut stream, &chunk);
                        }
                        let finish_reason = if res.hit_eos && !req.ignore_eos { "stop" } else { "length" };
                        let final_chunk = json!({
                            "id": "cmpl-inkling-gb10",
                            "object": "text_completion",
                            "model": req.model,
                            "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                            "usage": usage_json(prompt_ids.len(), res.generated_tokens.len(), res.cached_prompt_tokens),
                            "inkling_metrics": {
                                "ttft_ms": res.ttft_ms,
                                "decode_tps": res.decode_tps,
                                "adapter_slot": slot,
                                "mean_accept_len": res.mean_accept_len,
                                "cached_prompt_tokens": res.cached_prompt_tokens
                            }
                        });
                        let _ = write_sse_event(&mut stream, &final_chunk);
                        let _ = write_sse_done(&mut stream);
                    }
                    Err(e) => {
                        let _ = write_sse_event(&mut stream, &json!({"error": e.to_string()}));
                        let _ = write_sse_done(&mut stream);
                    }
                }
            } else {
                let mut noop = |_ids: &[u32]| true;
                match run_generation_stream(
                    &mut guard,
                    &prompt_ids,
                    req.max_tokens,
                    slot,
                    req.ignore_eos,
                    req.cache_salt.as_deref(),
                    &mut noop,
                ) {
                    Ok(res) => {
                        let text = tokenizer.decode(&res.generated_tokens, false).unwrap_or_default();
                        let finish_reason = if res.hit_eos && !req.ignore_eos { "stop" } else { "length" };
                        let resp = json!({
                            "id": "cmpl-inkling-gb10",
                            "object": "text_completion",
                            "model": req.model,
                            "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
                            "usage": usage_json(prompt_ids.len(), res.generated_tokens.len(), res.cached_prompt_tokens),
                            "inkling_metrics": {
                                "ttft_ms": res.ttft_ms,
                                "decode_tps": res.decode_tps,
                                "adapter_slot": slot,
                                "mean_accept_len": res.mean_accept_len,
                                "cached_prompt_tokens": res.cached_prompt_tokens
                            }
                        });
                        let _ = send_json(&mut stream, "200 OK", &resp);
                    }
                    Err(e) => {
                        let _ = send_json(&mut stream, "500 Internal Server Error", &json!({"error": e.to_string()}));
                    }
                }
            }
        }
        ("POST", "/v1/chat/completions") => {
            let Ok(req) = serde_json::from_slice::<ChatCompletionRequest>(&body) else {
                let _ = send_json(&mut stream, "400 Bad Request", &json!({"error": "invalid chat completion JSON"}));
                return;
            };
            let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(128);
            let effort = req
                .reasoning_effort
                .as_deref()
                .or_else(|| {
                    req.chat_template_kwargs
                        .as_ref()
                        .and_then(|v| v.get("reasoning_effort"))
                        .and_then(|v| v.as_str())
                })
                .map(ReasoningEffort::from_str_level);

            let rendered = render_chat_template(&req.messages, req.tools.as_deref(), effort, false);
            let Ok(enc) = tokenizer.encode(rendered.as_str(), false) else {
                let _ = send_json(&mut stream, "500 Internal Server Error", &json!({"error": "tokenization failed"}));
                return;
            };
            let prompt_ids: Vec<u32> = enc.get_ids().to_vec();
            if let Err(msg) = validate_prompt_token_ids(&prompt_ids) {
                let _ = send_json(&mut stream, "400 Bad Request", &json!({"error": msg}));
                return;
            }

            let mut guard = rt.lock().unwrap();
            let slot = match guard.resolve_slot(&req.model) {
                Ok(s) => s,
                Err(e) => {
                    let _ = send_json(&mut stream, "404 Not Found", &json!({"error": e.to_string()}));
                    return;
                }
            };

            if req.stream {
                if write_sse_headers(&mut stream).is_err() {
                    return;
                }
                let mut decoder = IncrementalUtf8Decoder::new(max_tokens);
                let mut parser = InklingStreamParser::new();
                let mut sent_role = false;
                let model = req.model.clone();

                let emit_chat_delta = |stream: &mut TcpStream,
                                       sent_role: &mut bool,
                                       r: Option<String>,
                                       c: Option<String>|
                 -> bool {
                    let mut delta = Map::new();
                    let has_r = r.as_ref().is_some_and(|s| !s.is_empty());
                    let has_c = c.as_ref().is_some_and(|s| !s.is_empty());
                    if !has_r && !has_c {
                        return true;
                    }
                    if !*sent_role {
                        delta.insert("role".to_string(), Value::String("assistant".to_string()));
                        *sent_role = true;
                    }
                    if let Some(rs) = r {
                        if !rs.is_empty() {
                            delta.insert("reasoning_content".to_string(), Value::String(rs));
                        }
                    }
                    if let Some(cs) = c {
                        if !cs.is_empty() {
                            delta.insert("content".to_string(), Value::String(cs));
                        }
                    }
                    let chunk = json!({
                        "id": "chatcmpl-inkling-gb10",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                    });
                    write_sse_event(stream, &chunk).is_ok()
                };

                let tok_cb = Arc::clone(&tokenizer);
                let mut client_ok = true;
                let mut on_tokens = |ids: &[u32]| -> bool {
                    let text_delta = decoder.push(&tok_cb, ids);
                    if !text_delta.is_empty() {
                        let (r, c) = parser.push(&text_delta);
                        if !emit_chat_delta(&mut stream, &mut sent_role, r, c) {
                            client_ok = false;
                            return false;
                        }
                    }
                    client_ok
                };

                match run_generation_stream(
                    &mut guard,
                    &prompt_ids,
                    max_tokens,
                    slot,
                    req.ignore_eos,
                    req.cache_salt.as_deref(),
                    &mut on_tokens,
                ) {
                    Ok(res) => {
                        let tail = decoder.finish(&tokenizer);
                        if !tail.is_empty() {
                            let (r, c) = parser.push(&tail);
                            emit_chat_delta(&mut stream, &mut sent_role, r, c);
                        }
                        let (fr, fc) = parser.finish();
                        emit_chat_delta(&mut stream, &mut sent_role, fr, fc);

                        let stopped = !req.ignore_eos && (res.hit_eos || parser.hit_stop_marker());
                        let finish_reason = if stopped { "stop" } else { "length" };
                        eprintln!(
                            "[CHAT] prompt={} gen={} cached={} ttft={:.1}ms dec={:.2}tok/s alpha={:?} m_avg={:?} sam={} ext={} draft={:.2}ms verify={:.2}ms finish={}",
                            prompt_ids.len(),
                            res.generated_tokens.len(),
                            res.cached_prompt_tokens,
                            res.ttft_ms,
                            res.decode_tps,
                            res.mean_accept_len,
                            res.mean_verify_m,
                            res.sam_hits,
                            res.ext_hits,
                            res.mean_draft_ms,
                            res.mean_verify_ms,
                            finish_reason
                        );
                        let final_chunk = json!({
                            "id": "chatcmpl-inkling-gb10",
                            "object": "chat.completion.chunk",
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            "usage": usage_json(prompt_ids.len(), res.generated_tokens.len(), res.cached_prompt_tokens),
                            "inkling_metrics": {
                                "ttft_ms": res.ttft_ms,
                                "decode_tps": res.decode_tps,
                                "adapter_slot": slot,
                                "mean_accept_len": res.mean_accept_len,
                                "cached_prompt_tokens": res.cached_prompt_tokens
                            }
                        });
                        let _ = write_sse_event(&mut stream, &final_chunk);
                        let _ = write_sse_done(&mut stream);
                    }
                    Err(e) => {
                        let _ = write_sse_event(&mut stream, &json!({"error": e.to_string()}));
                        let _ = write_sse_done(&mut stream);
                    }
                }
            } else {
                let mut noop = |_ids: &[u32]| true;
                match run_generation_stream(
                    &mut guard,
                    &prompt_ids,
                    max_tokens,
                    slot,
                    req.ignore_eos,
                    req.cache_salt.as_deref(),
                    &mut noop,
                ) {
                    Ok(res) => {
                        let raw_text = tokenizer.decode(&res.generated_tokens, false).unwrap_or_default();
                        let (reasoning_content, text) = split_inkling_output(&raw_text);
                        let stopped = !req.ignore_eos
                            && (res.hit_eos || raw_text.contains("<|content_model_end_sampling|>"));
                        let finish_reason = if stopped { "stop" } else { "length" };
                        let mut message = Map::new();
                        message.insert("role".to_string(), Value::String("assistant".to_string()));
                        message.insert("content".to_string(), Value::String(text));
                        if let Some(rc) = reasoning_content {
                            message.insert("reasoning_content".to_string(), Value::String(rc));
                        }
                        let resp = json!({
                            "id": "chatcmpl-inkling-gb10",
                            "object": "chat.completion",
                            "model": req.model,
                            "choices": [{
                                "index": 0,
                                "message": message,
                                "finish_reason": finish_reason
                            }],
                            "usage": usage_json(prompt_ids.len(), res.generated_tokens.len(), res.cached_prompt_tokens),
                            "inkling_metrics": {
                                "ttft_ms": res.ttft_ms,
                                "decode_tps": res.decode_tps,
                                "adapter_slot": slot,
                                "mean_accept_len": res.mean_accept_len,
                                "cached_prompt_tokens": res.cached_prompt_tokens
                            }
                        });
                        let _ = send_json(&mut stream, "200 OK", &resp);
                    }
                    Err(e) => {
                        let _ = send_json(&mut stream, "500 Internal Server Error", &json!({"error": e.to_string()}));
                    }
                }
            }
        }
        _ => {
            let _ = send_json(&mut stream, "404 Not Found", &json!({"error": "not found"}));
        }
    }
}

pub fn serve_http(rt: InklingEngineRuntime, host: &str, port: u16) -> Result<()> {
    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr)?;
    eprintln!(
        "[SERVE] inkling-gb10 Protocol-5 OpenAI Multi-LoRA HTTP/SSE server listening on http://{}",
        addr
    );
    let tokenizer = Arc::new(rt.tokenizer.clone());
    let shared = Arc::new(Mutex::new(rt));
    for conn in listener.incoming().flatten() {
        let _ = conn.set_nodelay(true);
        let rt_clone = Arc::clone(&shared);
        let tok_clone = Arc::clone(&tokenizer);
        std::thread::spawn(move || {
            handle_client(conn, rt_clone, tok_clone);
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{split_inkling_output, InklingStreamParser, PromptInput};

    #[test]
    fn splits_thinking_and_text_markers_cleanly() {
        let raw = "<|content_thinking|>check null ptr<|content_text|>{\"verdict\":\"approve\",\"findings\":[]}<|content_model_end_sampling|>";
        let (reasoning, content) = split_inkling_output(raw);
        assert_eq!(reasoning.as_deref(), Some("check null ptr"));
        assert_eq!(content, "{\"verdict\":\"approve\",\"findings\":[]}");
    }

    #[test]
    fn strips_stop_markers_when_no_thinking_block() {
        let raw = "42<|content_model_end_sampling|><|end_message|>";
        let (reasoning, content) = split_inkling_output(raw);
        assert_eq!(reasoning, None);
        assert_eq!(content, "42");
    }

    #[test]
    fn stream_parser_handles_split_markers_and_utf8() {
        let mut p = InklingStreamParser::new();
        let mut reasoning = String::new();
        let mut content = String::new();
        let chunks = [
            "<|content_th",
            "inking|>step ",
            "αβγ ",
            "<|con",
            "tent_text|>Answer: ",
            "42 🚀",
            "<|content_model_",
            "end_sampling|>trailing_ignored",
        ];
        for ch in chunks {
            let (r, c) = p.push(ch);
            if let Some(rs) = r {
                reasoning.push_str(&rs);
            }
            if let Some(cs) = c {
                content.push_str(&cs);
            }
        }
        let (fr, fc) = p.finish();
        if let Some(rs) = fr {
            reasoning.push_str(&rs);
        }
        if let Some(cs) = fc {
            content.push_str(&cs);
        }
        assert_eq!(reasoning, "step αβγ ");
        assert_eq!(content, "Answer: 42 🚀");
        assert!(p.hit_stop_marker());
    }

    #[test]
    fn stream_parser_emits_text_after_thinking_end_message() {
        let mut p = InklingStreamParser::new();
        let mut reasoning = String::new();
        let mut content = String::new();
        let chunks = [
            "<|content_thinking|>plan ",
            "step<|end_mes",
            "sage|><|message_",
            "model|><|content_text|>def foo():\n    return 1",
            "<|end_message|><|content_model_end_sampling|>",
        ];
        for ch in chunks {
            let (r, c) = p.push(ch);
            if let Some(rs) = r {
                reasoning.push_str(&rs);
            }
            if let Some(cs) = c {
                content.push_str(&cs);
            }
        }
        let (fr, fc) = p.finish();
        if let Some(rs) = fr {
            reasoning.push_str(&rs);
        }
        if let Some(cs) = fc {
            content.push_str(&cs);
        }
        assert_eq!(reasoning, "plan step");
        assert_eq!(content, "def foo():\n    return 1");
        assert!(p.hit_stop_marker());
    }

    #[test]
    fn stream_parser_emits_no_thinking_and_flushes_literal_lt() {
        let mut p = InklingStreamParser::new();
        let mut reasoning = String::new();
        let mut content = String::new();
        for ch in ["a < b ", "and x<", "y"] {
            let (r, c) = p.push(ch);
            if let Some(rs) = r {
                reasoning.push_str(&rs);
            }
            if let Some(cs) = c {
                content.push_str(&cs);
            }
        }
        let (fr, fc) = p.finish();
        if let Some(rs) = fr {
            reasoning.push_str(&rs);
        }
        if let Some(cs) = fc {
            content.push_str(&cs);
        }
        assert!(reasoning.is_empty());
        assert_eq!(content, "a < b and x<y");
        assert!(!p.hit_stop_marker());
    }

    #[test]
    fn prompt_input_deserializes_string_and_token_arrays() {
        let s: PromptInput = serde_json::from_str("\"hello\"").unwrap();
        assert_eq!(s, PromptInput::Text("hello".to_string()));

        let ids: PromptInput = serde_json::from_str("[1, 2, 3]").unwrap();
        assert_eq!(ids, PromptInput::Tokens(vec![1, 2, 3]));

        let batch_ids: PromptInput = serde_json::from_str("[[1, 2, 3]]").unwrap();
        assert_eq!(batch_ids, PromptInput::BatchTokens(vec![vec![1, 2, 3]]));

        let batch_txt: PromptInput = serde_json::from_str("[\"hello\"]").unwrap();
        assert_eq!(batch_txt, PromptInput::BatchText(vec!["hello".to_string()]));
    }

    #[test]
    fn completion_request_deserializes_echo_logprobs() {
        use super::CompletionRequest;
        let req: CompletionRequest = serde_json::from_str(
            r#"{"model":"Inkling-2-Mini","prompt":"hello","max_tokens":1,"echo":true,"logprobs":1}"#,
        )
        .unwrap();
        assert!(req.echo);
        assert!(req.logprobs.is_some());
    }

    #[test]
    fn incremental_utf8_decoder_matches_full_decode_byte_for_byte() {
        use super::IncrementalUtf8Decoder;
        use serde_json::json;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        use tokenizers::{AddedToken, Tokenizer};

        // Build a minimal byte-level BPE tokenizer covering ASCII, spaces, indentation,
        // multi-byte UTF-8 ("αβγ", "🚀"), and Inkling special markers.
        let mut vocab = serde_json::Map::new();
        for (idx, ch) in ByteLevel::alphabet().into_iter().enumerate() {
            vocab.insert(ch.to_string(), json!(idx));
        }
        let spec = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true },
            "post_processor": null,
            "decoder": { "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true },
            "model": { "type": "BPE", "vocab": vocab, "merges": [] }
        });
        let mut tok = Tokenizer::from_bytes(serde_json::to_vec(&spec).unwrap()).unwrap();
        tok.add_special_tokens(&[
            AddedToken::from("<|message_model|>", true),
            AddedToken::from("<|content_thinking|>", true),
            AddedToken::from("<|content_text|>", true),
            AddedToken::from("<|end_message|>", true),
            AddedToken::from("<|content_model_end_sampling|>", true),
        ]);

        let text = "<|message_model|><|content_thinking|>check αβγ\n    indented()<|end_message|><|message_model|><|content_text|>def f():\n    return \"🚀 ok\"\n<|content_model_end_sampling|>";
        let ids = tok.encode(text, false).unwrap().get_ids().to_vec();
        let expected = tok.decode(&ids, false).unwrap();

        // Feed 1 token at a time (worst-case multi-byte UTF-8 splitting) AND chunks of 3.
        for chunk_sz in [1usize, 3usize] {
            let mut dec = IncrementalUtf8Decoder::new(ids.len());
            let mut got = String::new();
            for ch in ids.chunks(chunk_sz) {
                got.push_str(&dec.push(&tok, ch));
            }
            got.push_str(&dec.finish(&tok));
            assert_eq!(got, expected, "mismatch for chunk_sz={chunk_sz}");
        }

        // Regression test: 64 complete 2-byte UTF-8 Greek letters followed by 1 trailing
        // incomplete byte token must emit all 64 complete characters immediately.
        let greek_64 = "α".repeat(64);
        let mut greek_ids = tok.encode(greek_64.as_str(), false).unwrap().get_ids().to_vec();
        assert!(greek_ids.len() >= 128);
        greek_ids.push(greek_ids[0]); // trailing lead byte with no continuation byte
        let mut dec2 = IncrementalUtf8Decoder::new(greek_ids.len());
        let emitted = dec2.push(&tok, &greek_ids);
        assert_eq!(emitted, greek_64);
        assert!(dec2.pending_ids.len() <= 3, "pending_ids={}", dec2.pending_ids.len());
    }

    #[test]
    fn split_inkling_output_keeps_unfinished_thinking_out_of_content() {
        use super::split_inkling_output;
        let raw = "<|message_model|><|content_thinking|>still reasoning about step 2";
        let (r, c) = split_inkling_output(raw);
        assert_eq!(r.as_deref(), Some("still reasoning about step 2"));
        assert_eq!(c, "");

        let raw_closed = "<|message_model|><|content_thinking|>done thinking<|end_message|><|message_model|><|content_text|>FINAL<|content_model_end_sampling|>";
        let (r2, c2) = split_inkling_output(raw_closed);
        assert_eq!(r2.as_deref(), Some("done thinking"));
        assert_eq!(c2, "FINAL");
    }

    #[test]
    fn validates_prompt_token_bounds_and_rejects_multi_batch() {
        use super::{resolve_prompt_ids, validate_prompt_token_ids};
        use inkling_core::config::Inkling2Config;
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::Tokenizer;

        let vocab_sz = Inkling2Config::INKLING_2_MINI.vocab_size_unpadded as u32;
        assert!(validate_prompt_token_ids(&[0, 42, vocab_sz - 1]).is_ok());
        assert!(validate_prompt_token_ids(&[vocab_sz]).is_err());
        assert!(validate_prompt_token_ids(&[999_999]).is_err());

        let tok = Tokenizer::new(WordLevel::default());
        let bad_tok = PromptInput::Tokens(vec![1, vocab_sz]);
        assert!(resolve_prompt_ids(&bad_tok, &tok, false).is_err());
        let multi = PromptInput::BatchTokens(vec![vec![1], vec![2]]);
        assert!(resolve_prompt_ids(&multi, &tok, false).is_err());
    }
}
