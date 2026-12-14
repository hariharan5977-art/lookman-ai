//! Prompts and sampling the way ai_engine/serve_lookman_model.py built them, sent to llama-server's
//! OpenAI-compatible endpoint: the Lookman system prompt, the last 12 turns, an optional image on the latest
//! user turn, `max_tokens or 512` (at most 1024), `temperature or 0.3` with top-p 0.9 and the base model's
//! top-k 20, and greedy decoding at a temperature of 0.05 or below.

use std::time::Duration;

use futures_util::{Stream, StreamExt};
use serde_json::{json, Value};

use super::runtime::LlamaServer;
use super::{LlmConfig, SYSTEM_PROMPT};

const HISTORY_TURNS: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenParams {
    pub max_tokens: u64,
    pub temperature: f64,
}

impl Default for GenParams {
    fn default() -> Self {
        Self { max_tokens: 512, temperature: 0.3 }
    }
}

impl GenParams {
    /// The request's `max_tokens` and `temperature` with the PyTorch server's rules (Python `or`: 0 or
    /// missing falls back to the default).
    pub fn from_request(body: &Value) -> Self {
        let max_tokens = body.get("max_tokens").and_then(Value::as_f64).filter(|n| *n != 0.0).unwrap_or(512.0);
        let temperature = body.get("temperature").and_then(Value::as_f64).filter(|t| *t != 0.0).unwrap_or(0.3);
        Self { max_tokens: max_tokens.clamp(1.0, 1024.0) as u64, temperature }
    }

    fn sampling(&self) -> Value {
        if self.temperature > 0.05 {
            json!({"temperature": self.temperature, "top_p": 0.9, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0})
        } else {
            json!({"temperature": 0.0})
        }
    }
}

/// Python's `str(value or "")` for message content.
fn content_text(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => String::new(),
        Some(Value::Bool(true)) => "True".into(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) if n.as_f64() == Some(0.0) => String::new(),
        Some(Value::Array(a)) if a.is_empty() => String::new(),
        Some(Value::Object(o)) if o.is_empty() => String::new(),
        Some(other) => other.to_string(),
    }
}

/// An image as a data URL llama-server accepts: base64 with or without a `data:` prefix.
pub fn image_data_url(image: &str) -> String {
    let payload = match image.strip_prefix("data:") {
        Some(rest) if rest.contains(',') => rest.split_once(',').unwrap().1,
        _ => image,
    };
    let payload: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
    format!("data:image/jpeg;base64,{payload}")
}

/// System prompt + the last 12 messages; the image goes with the last message when that is the user's.
pub fn build_messages(messages: &[Value], image: Option<&str>) -> Vec<Value> {
    let mut out = vec![json!({"role": "system", "content": SYSTEM_PROMPT})];
    let recent = &messages[messages.len().saturating_sub(HISTORY_TURNS)..];
    for (i, msg) in recent.iter().enumerate() {
        let role = if msg.get("role").and_then(Value::as_str) == Some("assistant") { "assistant" } else { "user" };
        let text = content_text(msg.get("content"));
        let with_image = image.filter(|img| !img.is_empty() && i == recent.len() - 1 && role == "user");
        out.push(match with_image {
            Some(img) => json!({"role": role, "content": [
                {"type": "image_url", "image_url": {"url": image_data_url(img)}},
                {"type": "text", "text": text}
            ]}),
            None => json!({"role": role, "content": text}),
        });
    }
    out
}

pub struct Engine {
    /// The llama-server this engine started (None when connected to one already running).
    server: Option<LlamaServer>,
    base_url: String,
    api_key: String,
    device_name: String,
    http: reqwest::Client,
    /// `provider` in answers, e.g. "Lookman-AI-v1 llama.cpp GGUF (NVIDIA GeForce RTX 5070)".
    pub provider: String,
    pub vision: bool,
}

impl Engine {
    /// Starts llama-server with the configured model and connects to it.
    pub async fn start(cfg: &LlmConfig) -> Result<Self, String> {
        let server = LlamaServer::start(cfg).await?;
        let mut engine = Self::connect(&server.base_url, &server.api_key, &server.device_name, cfg)?;
        engine.server = Some(server);
        Ok(engine)
    }

    /// Connects to a llama-server (or another OpenAI-compatible server) that is already running.
    pub fn connect(base_url: &str, api_key: &str, device_name: &str, cfg: &LlmConfig) -> Result<Self, String> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(10))
            .read_timeout(Duration::from_secs(300))
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            server: None,
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key: api_key.to_string(),
            device_name: device_name.to_string(),
            http,
            provider: format!("{} llama.cpp GGUF ({device_name})", cfg.model_label),
            vision: cfg.mmproj.is_some(),
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    fn exited(&self) -> bool {
        self.server.as_ref().is_some_and(LlamaServer::exited)
    }

    fn request(
        &self,
        messages: &[Value],
        image: Option<&str>,
        params: GenParams,
        stream: bool,
    ) -> reqwest::RequestBuilder {
        let mut body = json!({
            "messages": build_messages(messages, image),
            "max_tokens": params.max_tokens,
            "stream": stream,
        });
        if let (Some(b), Value::Object(s)) = (body.as_object_mut(), params.sampling()) {
            b.extend(s);
        }
        self.http.post(format!("{}/v1/chat/completions", self.base_url)).bearer_auth(&self.api_key).json(&body)
    }

    /// A whole answer, trimmed like the PyTorch server's.
    pub async fn complete(&self, messages: &[Value], image: Option<&str>, params: GenParams) -> Result<String, String> {
        let res = self.request(messages, image, params, false).send().await.map_err(|e| self.failure(e))?;
        if !res.status().is_success() {
            return Err(error_message(res).await);
        }
        let data: Value = res.json().await.map_err(|e| self.failure(e))?;
        Ok(data["choices"][0]["message"]["content"].as_str().unwrap_or_default().trim().to_string())
    }

    /// The answer as it is generated, piece by piece.
    pub fn stream(
        &self,
        messages: &[Value],
        image: Option<&str>,
        params: GenParams,
    ) -> impl Stream<Item = Result<String, String>> + Send + 'static {
        let request = self.request(messages, image, params, true);
        let stopped = self.exited();
        async_stream::stream! {
            if stopped {
                yield Err("the model process (llama-server) has stopped".to_string());
                return;
            }
            let res = match request.send().await {
                Ok(r) => r,
                Err(e) => { yield Err(e.without_url().to_string()); return; }
            };
            if !res.status().is_success() {
                yield Err(error_message(res).await);
                return;
            }
            let mut body = res.bytes_stream();
            let mut pending: Vec<u8> = Vec::new();
            while let Some(chunk) = body.next().await {
                match chunk {
                    Ok(bytes) => pending.extend_from_slice(&bytes),
                    Err(e) => { yield Err(e.without_url().to_string()); return; }
                }
                // Only complete lines are decoded, so a character split across reads stays whole.
                while let Some(end) = pending.iter().position(|b| *b == b'\n') {
                    let line: Vec<u8> = pending.drain(..=end).collect();
                    let line = String::from_utf8_lossy(&line);
                    let Some(data) = line.trim_end().strip_prefix("data: ") else { continue };
                    if data == "[DONE]" {
                        return;
                    }
                    match parse_stream_event(data) {
                        Ok(Some(text)) => yield Ok(text),
                        Ok(None) => {}
                        Err(e) => { yield Err(e); return; }
                    }
                }
            }
        }
    }

    /// The error for the caller. llama-server's log (file paths, GPU details) goes to this console only, never
    /// into the message, which `ai:serve` sends to HTTP clients; the URL is left out too (it names the private port).
    fn failure(&self, e: reqwest::Error) -> String {
        match &self.server {
            Some(server) if server.exited() => {
                eprintln!("[Lookman AI] llama-server stopped. Its last output:\n{}", server.log_tail());
                "the model process (llama-server) stopped; its log is in the lookman-ai console".to_string()
            }
            _ => e.without_url().to_string(),
        }
    }
}

/// One `data:` event from llama-server's stream: the text it adds, if any.
pub fn parse_stream_event(data: &str) -> Result<Option<String>, String> {
    let event: Value = serde_json::from_str(data).map_err(|e| format!("unreadable stream event: {e}"))?;
    if let Some(error) = event.get("error") {
        return Err(error
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| error.to_string()));
    }
    Ok(event["choices"][0]["delta"]["content"].as_str().filter(|t| !t.is_empty()).map(str::to_string))
}

async fn error_message(res: reqwest::Response) -> String {
    let status = res.status();
    let text = res.text().await.unwrap_or_default();
    let message = serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
        .unwrap_or(text);
    format!("llama-server answered {status}: {message}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_settings_follow_the_pytorch_server() {
        let p = |v: Value| GenParams::from_request(&v);
        assert_eq!(p(json!({})), GenParams { max_tokens: 512, temperature: 0.3 });
        assert_eq!(p(json!({"max_tokens": 0, "temperature": 0})), GenParams { max_tokens: 512, temperature: 0.3 });
        assert_eq!(
            p(json!({"max_tokens": 5000, "temperature": 0.9})),
            GenParams { max_tokens: 1024, temperature: 0.9 }
        );
        assert_eq!(p(json!({"temperature": 0.01})).sampling(), json!({"temperature": 0.0}));
        assert_eq!(p(json!({})).sampling()["top_k"], json!(20));
    }

    #[test]
    fn messages_keep_the_last_twelve_and_attach_the_image() {
        let msgs: Vec<Value> = (0..14)
            .map(|i| json!({"role": if i % 2 == 0 { "user" } else { "assistant" }, "content": format!("m{i}")}))
            .collect();
        let mut last_user = msgs.clone();
        last_user.push(json!({"role": "user", "content": "what is this?"}));
        let built = build_messages(&last_user, Some("data:image/png;base64,AAAA\n"));
        assert_eq!(built.len(), 13);
        assert_eq!(built[0]["role"], "system");
        assert_eq!(built[1]["content"], "m3");
        assert_eq!(built[12]["content"][0]["image_url"]["url"], "data:image/jpeg;base64,AAAA");
        assert_eq!(built[12]["content"][1]["text"], "what is this?");
        // No image when the last message is not the user's; odd roles count as user.
        let built = build_messages(
            &[json!({"role": "user", "content": null}), json!({"role": "assistant", "content": 5})],
            Some("AAAA"),
        );
        assert_eq!((built[1]["content"].clone(), built[2]["content"].clone()), (json!(""), json!("5")));
        assert_eq!(build_messages(&[json!({"role": "tool", "content": "x"})], None)[1]["role"], "user");
    }

    #[test]
    fn stream_events() {
        assert_eq!(parse_stream_event(r#"{"choices":[{"delta":{"content":"Hi"}}]}"#), Ok(Some("Hi".into())));
        assert_eq!(parse_stream_event(r#"{"choices":[{"delta":{}}]}"#), Ok(None));
        assert_eq!(parse_stream_event(r#"{"error":{"message":"bad"}}"#), Err("bad".into()));
    }
}
