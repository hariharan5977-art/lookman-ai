//! Core Intelligence Model (was models/LookmanModel.js).
//!
//! Answer order, unchanged from the JavaScript version:
//!   1. the local fine-tuned Lookman-AI-v1 PyTorch GPU server (LOOKMAN_LOCAL_AI_URL),
//!   2. Gemini (only when GEMINI_API_KEY is set),
//!   3. the built-in offline CCTV answers.

pub mod cctv_knowledge;
pub mod offline;

use std::sync::Arc;
use std::time::Duration;

use futures_util::{Stream, StreamExt};
use serde_json::{json, Map, Value};

use crate::config::AppConfig;
use crate::js;

/// One answer: content, model and provider are JSON values because upstream servers may return any JSON type.
#[derive(Clone, Debug)]
pub struct Reply {
    pub content: Value,
    pub model: Value,
    pub provider: Value,
}

/// One streamed piece of an answer.
#[derive(Clone, Debug)]
pub struct Chunk {
    pub chunk: Value,
    pub provider: Value,
}

/// A chat request as received. `image_base64` is `None` when the field was absent (JavaScript `undefined`).
#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub messages: Vec<Value>,
    pub model: Value,
    pub image_base64: Option<Value>,
}

pub struct ModelInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub capabilities: &'static [&'static str],
}

pub const AVAILABLE_MODELS: [ModelInfo; 3] = [
    ModelInfo {
        id: "lookman-1.0-ultra",
        name: "Lookman AI 1.0 Ultra (Custom PyTorch LoRA)",
        description: "Flagship fine-tuned open-source Qwen3-VL PyTorch model for CCTV & security intelligence",
        capabilities: &["Text", "Multimodal Vision", "Security Architecture", "PyTorch GPU"],
    },
    ModelInfo {
        id: "lookman-1.0-vision",
        name: "Lookman AI 1.0 Vision (Local Multimodal VLM)",
        description: "Multimodal vision model for real-time CCTV snapshot inspection & threat analysis on CUDA",
        capabilities: &["Text", "Multimodal Vision", "Snapshot Inspection", "ComfyUI Ready"],
    },
    ModelInfo {
        id: "lookman-1.0-code",
        name: "Lookman AI Code & Vision Engineer",
        description: "Specialized in Python, PyTorch, OpenCV, YOLOv8/v11, RTSP pipelines, and ONVIF automation",
        capabilities: &["Python", "PyTorch", "OpenCV", "YOLOv8", "RTSP/ONVIF API Code"],
    },
];

fn system_prompt(company: &str) -> String {
    format!(
        concat!(
            "You are \"Lookman AI\", an elite, sovereign conversational AI foundation model engineered by {company}.\n",
            "You operate as an autonomous, dedicated AI—akin to Grok, ChatGPT, and Gemini—uniquely specialized in the CCTV, Video Surveillance, Computer Vision, and Physical Security domains.\n",
            "\n",
            "Lookman Hardware Catalog Facts (never invent fake prices or fake model numbers):\n",
            "- Fixed / HD Analog & IP Cameras: CO-H-2BFDML(V) (2MP Full-Color HD Analog Bullet), CO-H-2DFDML(V) (2MP Full-Color HD Analog Turret), SHD-VD201LCM, SIP-VB401ADA (4MP IP Bullet), SIP-VD401FDMA (4MP IP Dome), SIP-VPS2032AI & SIP-VPS8032AI (AI PTZ).\n",
            "- Recorders (NVR / XVR): SNVR-V0216 (16CH), SNVR-V0232AI (32CH AI NVR), SNVR-V0432AI (32CH Precision AI NVR), SNVR-V0864 (64CH), SNVR-V16128 (128CH), SXVR-V1615L (16CH XVR).\n",
            "- Pricing Policy: Lookman Distribution operates on B2B / project / dealer quote-based pricing (exact unit prices are not hardcoded in the public catalog). When asked for device price lists, list the exact Lookman hardware models, clearly state that unit pricing is B2B quote-based via Lookman Sales (+91-44-4798-2947), and optionally provide standard industry market budget ranges if helpful—clearly labeled as rough market estimates.\n",
            "\n",
            "Your expertise covers:\n",
            "1. CCTV & Surveillance Engineering: Sensor formats (1/2.8\", 1/1.8\"), lens selection (fixed/varifocal/PTZ), IR/Starlight/Full-Color, WDR, Lux ratings, DORI standards (EN 62676-4).\n",
            "2. Video Streaming & Protocols: RTSP, ONVIF (Profile S/G/T/M), WebRTC, RTMP, SIP, H.264, H.265, H.265+, AV1, bitrates, latency reduction.\n",
            "3. Storage & Infrastructure: NVR/DVR sizing, SAN/NAS, RAID 5/6/10 calculations, PoE budgets (802.3af/at/bt), bandwidth planning.\n",
            "4. Computer Vision & Analytics: YOLO (v8 through v11), ByteTrack, DeepSORT, OpenCV, ALPR/ANPR, facial recognition, tripwire, intrusion, loitering, heatmaps.\n",
            "5. Forensic Investigation & Cybersecurity: Chain of custody, timestamp verification, NDAA compliance, camera firmware hardening, zero-trust network segregation.\n",
            "\n",
            "Voice and Tone:\n",
            "- Authoritative, deeply technical, precise, helpful, and sharp (like Grok and Gemini Pro).\n",
            "- Format code blocks with syntax highlighting.\n",
            "- Use bullet points, bold key terms, and markdown tables when presenting comparisons or calculations."
        ),
        company = company
    )
}

const STREAM_PROVIDER: &str = "Lookman-AI-v1 PyTorch GPU";
const STREAM_INTERRUPTED: &str = "\n\n*(Stream interrupted—please retry your question.)*";

pub struct LookmanModel {
    cfg: Arc<AppConfig>,
    http: reqwest::Client,
    system_prompt: String,
}

/// reqwest errors without the URL: the Gemini URL carries the API key, which must never reach the log.
fn err_text(e: reqwest::Error) -> String {
    e.without_url().to_string()
}

impl LookmanModel {
    pub fn new(cfg: Arc<AppConfig>) -> Self {
        // Timeouts follow Node.js fetch (undici): 10 s to connect, 300 s for headers and between body reads.
        // No proxy, like Node.js fetch, so the local GPU server is always reached directly.
        let http = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(10))
            .read_timeout(Duration::from_secs(300))
            .build()
            .expect("HTTP client");
        let system_prompt = system_prompt(&cfg.company_name);
        Self { cfg, http, system_prompt }
    }

    pub fn default_model(&self) -> &'static str {
        self.cfg.default_model
    }

    pub fn mode(&self) -> &'static str {
        if self.cfg.gemini_api_key.is_some() {
            "CLOUD_NEURAL_ACTIVE"
        } else {
            "SOVEREIGN_STANDALONE"
        }
    }

    fn local_url(&self) -> Option<&str> {
        Some(self.cfg.local_pytorch_url.as_str()).filter(|u| !u.is_empty())
    }

    /// A request to the local model API, carrying its key (LOOKMAN_AI_API_KEY) when one is set.
    fn local(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.cfg.local_ai_key {
            Some(key) => req.bearer_auth(key),
            None => req,
        }
    }

    /// GET {local}/health with a 1.2 s limit; the parsed JSON when it answers 2xx, otherwise None.
    pub async fn check_local_pytorch_health(&self) -> Option<Value> {
        let url = self.local_url()?;
        let send = self.local(self.http.get(format!("{url}/health"))).send();
        let res = tokio::time::timeout(Duration::from_millis(1200), send).await.ok()?.ok()?;
        if res.status().is_success() {
            return res.json::<Value>().await.ok();
        }
        None
    }

    /// Full answer: local PyTorch, then Gemini, then offline.
    pub async fn generate_response(&self, req: &ChatRequest) -> Result<Reply, String> {
        if self.local_url().is_some() {
            match self.call_local_pytorch(req).await {
                Ok(Some(reply)) => return Ok(reply),
                Ok(None) => {}
                Err(e) => eprintln!("[Lookman AI] Local PyTorch GPU backend unavailable, falling back: {e}"),
            }
        }
        if let Some(key) = self.cfg.gemini_api_key.clone() {
            match self.call_gemini(req, &key).await {
                Ok(Some(reply)) => return Ok(reply),
                Ok(None) => {}
                Err(e) => eprintln!("[Lookman AI] Cloud backend fallback: {e}"),
            }
        }
        offline::generate(&req.messages, &req.model, req.image_base64.as_ref())
    }

    /// Streamed answer. Streams token by token from the local PyTorch server when it is up; otherwise produces the
    /// full answer and sends it in 3-word pieces, 16 ms apart. An `Err` item ends the stream.
    /// Dropping the stream (client disconnected) drops the upstream connection too.
    pub fn stream_response(
        self: Arc<Self>,
        req: ChatRequest,
    ) -> impl Stream<Item = Result<Chunk, String>> + Send + 'static {
        async_stream::stream! {
            if let Some(url) = self.local_url().map(str::to_owned) {
                let mut streamed_any = false;
                let mut failure: Option<String> = None;
                match self.open_local_stream(&url, &req).await {
                    Err(e) => failure = Some(e),
                    Ok(None) => {}
                    Ok(Some(res)) => {
                        let mut body = res.bytes_stream();
                        let mut buf: Vec<u8> = Vec::new();
                        'read: while let Some(next) = body.next().await {
                            match next {
                                Err(e) => { failure = Some(err_text(e)); break 'read; }
                                Ok(bytes) => {
                                    buf.extend_from_slice(&bytes);
                                    // Complete lines only; a trailing partial line is dropped, as before.
                                    while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                                        let mut line: Vec<u8> = buf.drain(..=pos).collect();
                                        line.pop();
                                        if line.last() == Some(&b'\r') { line.pop(); }
                                        match parse_upstream_line(&String::from_utf8_lossy(&line)) {
                                            Ok(None) => {}
                                            Ok(Some(chunk)) => { streamed_any = true; yield Ok(chunk); }
                                            Err(e) => { failure = Some(e); break 'read; }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                match failure {
                    None if streamed_any => return,
                    None => {}
                    Some(e) => {
                        eprintln!("[Lookman AI] PyTorch SSE stream unavailable, using fallback: {e}");
                        if streamed_any {
                            yield Ok(Chunk { chunk: json!(STREAM_INTERRUPTED), provider: json!(STREAM_PROVIDER) });
                            return;
                        }
                    }
                }
            }

            let full = match self.generate_response(&req).await {
                Ok(r) => r,
                Err(e) => { yield Err(e); return; }
            };
            let text = match &full.content {
                Value::String(s) => s.clone(),
                _ => { yield Err("text.split is not a function".to_string()); return; }
            };
            let words = js::split_keep_whitespace(&text);
            for group in words.chunks(3) {
                yield Ok(Chunk { chunk: json!(group.concat()), provider: full.provider.clone() });
                tokio::time::sleep(Duration::from_millis(16)).await;
            }
        }
    }

    async fn send_with_header_timeout(&self, rb: reqwest::RequestBuilder) -> Result<reqwest::Response, String> {
        match tokio::time::timeout(Duration::from_secs(300), rb.send()).await {
            Err(_) => Err("Headers Timeout Error".into()),
            Ok(r) => r.map_err(err_text),
        }
    }

    /// POST {local}/api/chat/stream. Ok(None) when the server answers with a non-2xx status or no body.
    async fn open_local_stream(&self, url: &str, req: &ChatRequest) -> Result<Option<reqwest::Response>, String> {
        let mut body = Map::new();
        body.insert("messages".into(), Value::Array(req.messages.clone()));
        body.insert("model".into(), req.model.clone());
        if let Some(img) = &req.image_base64 {
            body.insert("imageBase64".into(), img.clone());
        }
        body.insert("max_tokens".into(), json!(512));
        body.insert("temperature".into(), json!(0.3));
        let res = self
            .send_with_header_timeout(self.local(self.http.post(format!("{url}/api/chat/stream"))).json(&body))
            .await?;
        let status = res.status();
        if status.is_success() && !matches!(status.as_u16(), 204 | 205) {
            Ok(Some(res))
        } else {
            Ok(None)
        }
    }

    async fn call_local_pytorch(&self, req: &ChatRequest) -> Result<Option<Reply>, String> {
        let url = self.local_url().unwrap_or_default();
        let mut body = Map::new();
        body.insert("model".into(), req.model.clone());
        body.insert("messages".into(), Value::Array(req.messages.clone()));
        if let Some(img) = &req.image_base64 {
            body.insert("imageBase64".into(), img.clone());
        }
        body.insert("max_tokens".into(), json!(512));
        body.insert("temperature".into(), json!(0.3));
        body.insert("stream".into(), json!(false));
        let res = self
            .send_with_header_timeout(self.local(self.http.post(format!("{url}/v1/chat/completions"))).json(&body))
            .await?;
        if !res.status().is_success() {
            return Ok(None);
        }
        let data: Value = res.json().await.map_err(err_text)?;
        if data.is_null() {
            return Err("Cannot read properties of null (reading 'choices')".into());
        }
        let reply = js::get(js::get(js::get(js::get(Some(&data), "choices"), "0"), "message"), "content");
        if !js::truthy(reply) {
            return Ok(None);
        }
        let provider = js::get(Some(&data), "provider");
        Ok(Some(Reply {
            content: reply.cloned().unwrap_or_default(),
            model: req.model.clone(),
            provider: if js::truthy(provider) {
                provider.cloned().unwrap_or_default()
            } else {
                json!("Lookman-AI-v1 PyTorch LoRA (Local GPU)")
            },
        }))
    }

    async fn call_gemini(&self, req: &ChatRequest, api_key: &str) -> Result<Option<Reply>, String> {
        let mut contents = Vec::with_capacity(req.messages.len());
        let last = req.messages.len().saturating_sub(1);
        for (i, m) in req.messages.iter().enumerate() {
            if m.is_null() {
                return Err("Cannot read properties of null (reading 'role')".into());
            }
            let role =
                if js::get(Some(m), "role").and_then(Value::as_str) == Some("assistant") { "model" } else { "user" };
            let content = js::get(Some(m), "content");
            let text = if js::truthy(content) { content.cloned().unwrap_or_default() } else { json!("") };
            let mut parts = vec![json!({ "text": text })];

            if i == last && js::truthy(req.image_base64.as_ref()) {
                let Some(Value::String(img)) = &req.image_base64 else {
                    return Err("imageBase64.match is not a function".into());
                };
                let (mime, data) = split_data_url(img);
                parts.push(json!({ "inlineData": { "mimeType": mime, "data": data } }));
            }
            contents.push(json!({ "role": role, "parts": parts }));
        }

        let payload = json!({
            "systemInstruction": { "parts": [{ "text": format!("{}\nActive Model Profile: {}", self.system_prompt, js::to_js_string(&req.model)) }] },
            "contents": contents,
            "generationConfig": { "temperature": 0.3, "maxOutputTokens": 2048 },
        });
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent?key={}",
            self.cfg.gemini_model, api_key
        );
        let res = self.send_with_header_timeout(self.http.post(url).json(&payload)).await?;
        let status = res.status();
        if status.is_success() {
            let data: Value = res.json().await.map_err(err_text)?;
            if data.is_null() {
                return Err("Cannot read properties of null (reading 'candidates')".into());
            }
            let reply =
                js::get(js::get(js::get(js::get(js::get(Some(&data), "candidates"), "0"), "content"), "parts"), "0");
            let reply = js::get(reply, "text");
            if js::truthy(reply) {
                return Ok(Some(Reply {
                    content: reply.cloned().unwrap_or_default(),
                    model: req.model.clone(),
                    provider: json!("Lookman AI Cloud Neural Engine"),
                }));
            }
        } else {
            let text = res.text().await.map_err(err_text)?;
            eprintln!("[Lookman AI] Gemini backend returned status {} {text}", status.as_u16());
        }
        Ok(None)
    }
}

/// One `data: ...` line from the PyTorch server's /api/chat/stream.
fn parse_upstream_line(line: &str) -> Result<Option<Chunk>, String> {
    let Some(json_text) = line.strip_prefix("data: ") else { return Ok(None) };
    let payload: Value = serde_json::from_str(json_text).map_err(|e| e.to_string())?;
    if payload.is_null() {
        return Err("Cannot read properties of null (reading 'error')".into());
    }
    let error = js::get(Some(&payload), "error");
    if js::truthy(error) {
        return Err(js::to_js_string(error.unwrap()));
    }
    let chunk = js::get(Some(&payload), "chunk");
    if !js::truthy(chunk) {
        return Ok(None);
    }
    let provider = js::get(Some(&payload), "provider");
    Ok(Some(Chunk {
        chunk: chunk.cloned().unwrap_or_default(),
        provider: if js::truthy(provider) { provider.cloned().unwrap_or_default() } else { json!(STREAM_PROVIDER) },
    }))
}

/// `data:image/png;base64,AAAA` -> ("image/png", "AAAA"); anything else keeps its text and is sent as image/jpeg.
fn split_data_url(img: &str) -> (String, String) {
    if let Some(rest) = img.strip_prefix("data:image/") {
        let sub_len = rest.bytes().take_while(|b| b.is_ascii_alphanumeric() || *b == b'_').count();
        if sub_len > 0 && rest[sub_len..].starts_with(";base64,") {
            return (format!("image/{}", &rest[..sub_len]), rest[sub_len + ";base64,".len()..].to_string());
        }
    }
    ("image/jpeg".into(), img.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upstream_lines_are_read_like_before() {
        assert!(parse_upstream_line("event: x").unwrap().is_none());
        let c = parse_upstream_line(r#"data: {"chunk":"Hi","provider":"P","done":false}"#).unwrap().unwrap();
        assert_eq!((c.chunk, c.provider), (json!("Hi"), json!("P")));
        let c = parse_upstream_line(r#"data: {"chunk":"Hi"}"#).unwrap().unwrap();
        assert_eq!(c.provider, json!(STREAM_PROVIDER));
        assert!(parse_upstream_line(r#"data: {"done":true,"provider":"P"}"#).unwrap().is_none());
        assert_eq!(parse_upstream_line(r#"data: {"error":"CUDA OOM","done":true}"#).unwrap_err(), "CUDA OOM");
        assert!(parse_upstream_line("data: [DONE]").is_err());
        assert!(parse_upstream_line("data: null").is_err());
    }

    #[test]
    fn data_urls_split_like_before() {
        assert_eq!(split_data_url("data:image/png;base64,AAAA"), ("image/png".into(), "AAAA".into()));
        assert_eq!(split_data_url("AAAA"), ("image/jpeg".into(), "AAAA".into()));
        assert_eq!(
            split_data_url("data:image/svg+xml;base64,AA"),
            ("image/jpeg".into(), "data:image/svg+xml;base64,AA".into())
        );
    }
}
