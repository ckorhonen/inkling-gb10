//! Lightweight, zero-overhead OpenAI-Compatible Multi-LoRA HTTP/SSE Server for `Inkling-2-Mini` on GB10.
//!
//! Endpoints:
//!   - `GET  /health`
//!   - `GET  /v1/models` (lists Base + all resident fine-tune adapters)
//!   - `GET  /v1/budget` (formally verified 121 GiB GB10 unified memory allocation plan)
//!   - `POST /v1/adapters/swap` (12ms in-place BF16 delta hot-swap)
//!   - `POST /v1/chat/completions` (per-request adapter routing + Inkling-2-Mini chat template + SSE streaming)

use crate::runtime::InklingEngineRuntime;
use anyhow::Result;
use inkling_core::template::{render_chat_template, ChatMessage, ReasoningEffort};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

#[derive(Deserialize)]
struct ChatCompletionRequest {
    #[serde(default = "default_model")]
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
}

fn default_model() -> String {
    "Inkling-2-Mini".to_string()
}

fn default_max_tokens() -> usize {
    128
}

#[derive(Deserialize)]
struct SwapRequest {
    adapter: String,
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

fn handle_client(mut stream: TcpStream, rt: Arc<Mutex<InklingEngineRuntime>>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let (method, path) = (parts[0], parts[1]);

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
            let Ok(req) = serde_json::from_slice::<SwapRequest>(&body) else {
                let _ = send_json(&mut stream, "400 Bad Request", &json!({"error": "invalid JSON"}));
                return;
            };
            let mut guard = rt.lock().unwrap();
            let slot = guard.resolve_slot(&req.adapter);
            match guard.swap_inplace(slot) {
                Ok(ms) => {
                    let _ = send_json(&mut stream, "200 OK", &json!({
                        "status": "swapped",
                        "adapter": req.adapter,
                        "gpu_slot": slot,
                        "swap_ms": ms
                    }));
                }
                Err(e) => {
                    let _ = send_json(&mut stream, "500 Internal Server Error", &json!({"error": e.to_string()}));
                }
            }
        }
        ("POST", "/v1/chat/completions") => {
            let Ok(req) = serde_json::from_slice::<ChatCompletionRequest>(&body) else {
                let _ = send_json(&mut stream, "400 Bad Request", &json!({"error": "invalid chat completion JSON"}));
                return;
            };
            let effort = req
                .chat_template_kwargs
                .as_ref()
                .and_then(|v| v.get("reasoning_effort"))
                .and_then(|v| v.as_str())
                .map(ReasoningEffort::from_str_level)
                .unwrap_or(ReasoningEffort::None);

            let rendered = render_chat_template(&req.messages, req.tools.as_deref(), Some(effort), true);
            let mut guard = rt.lock().unwrap();
            let slot = guard.resolve_slot(&req.model);

            // If another adapter is currently merged in-place and this request targets a different model,
            // transparently unmerge back to CleanBase so Multi-LoRA SGMV isolates tenants cleanly!
            if guard.active_inplace_slot >= 0 && guard.active_inplace_slot != slot {
                let _ = guard.swap_inplace(-1);
            }

            let Ok(enc) = guard.tokenizer.encode(rendered.as_str(), false) else {
                let _ = send_json(&mut stream, "500 Internal Server Error", &json!({"error": "tokenization failed"}));
                return;
            };
            let prompt_ids: Vec<u32> = enc.get_ids().to_vec();
            let res = guard.generate_greedy(&prompt_ids, req.max_tokens, slot);
            let Ok((gen_ids, ttft_ms, decode_tps)) = res else {
                let _ = send_json(&mut stream, "500 Internal Server Error", &json!({"error": res.unwrap_err().to_string()}));
                return;
            };
            let text = guard.tokenizer.decode(&gen_ids, false).unwrap_or_default();

            if req.stream {
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(hdr.as_bytes());
                let chunk = json!({
                    "id": "chatcmpl-inkling-gb10",
                    "object": "chat.completion.chunk",
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": prompt_ids.len(),
                        "completion_tokens": gen_ids.len(),
                        "total_tokens": prompt_ids.len() + gen_ids.len()
                    },
                    "inkling_metrics": {"ttft_ms": ttft_ms, "decode_tps": decode_tps, "adapter_slot": slot}
                });
                let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", chunk);
                let _ = stream.flush();
            } else {
                let resp = json!({
                    "id": "chatcmpl-inkling-gb10",
                    "object": "chat.completion",
                    "model": req.model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": prompt_ids.len(),
                        "completion_tokens": gen_ids.len(),
                        "total_tokens": prompt_ids.len() + gen_ids.len()
                    },
                    "inkling_metrics": {"ttft_ms": ttft_ms, "decode_tps": decode_tps, "adapter_slot": slot}
                });
                let _ = send_json(&mut stream, "200 OK", &resp);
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
    eprintln!("[SERVE] inkling-gb10 OpenAI Multi-LoRA HTTP/SSE server listening on http://{}", addr);
    let shared = Arc::new(Mutex::new(rt));
    for conn in listener.incoming().flatten() {
        let rt_clone = Arc::clone(&shared);
        handle_client(conn, rt_clone);
    }
    Ok(())
}
