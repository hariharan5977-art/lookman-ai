//! Request bodies the way the Express app read them (`express.json` + `express.urlencoded({ extended: true })`,
//! 30 MB limit, then `req.body || {}` in every controller):
//! - `application/json`: parsed; an empty body is `{}`; the top level must be an object or array (strict mode).
//! - `application/x-www-form-urlencoded`: parsed into nested objects/arrays (`a[b]=1`, `a[]=1`, `a[0]=1`).
//! - anything else, or no body: `{}`.

use axum::body::Body;
use axum::extract::{FromRequest, Request};
use axum::http::{header, StatusCode};
use axum::response::Response;
use serde_json::{Map, Value};

use crate::controllers::html_error;

pub const BODY_LIMIT: usize = 30 * 1024 * 1024;

/// The parsed request body (`req.body || {}`).
pub struct JsBody(pub Value);

enum Kind {
    Json,
    Form,
}

impl<S: Send + Sync> FromRequest<S> for JsBody {
    type Rejection = Response;

    async fn from_request(req: Request, _state: &S) -> Result<Self, Self::Rejection> {
        let content_type =
            req.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_ascii_lowercase();
        let mut params = content_type.split(';').map(str::trim);
        let kind = match params.next().unwrap_or("") {
            "application/json" => Kind::Json,
            "application/x-www-form-urlencoded" => Kind::Form,
            _ => return Ok(JsBody(Value::Object(Map::new()))),
        };
        let charset = params.filter_map(|p| p.strip_prefix("charset=")).map(|c| c.trim_matches('"').to_string()).next();
        if let Some(cs) = charset {
            if cs != "utf-8" && cs != "utf8" && !(matches!(kind, Kind::Form) && cs == "us-ascii") {
                return Err(html_error(
                    StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    &format!("UnsupportedMediaTypeError: unsupported charset \"{}\"", cs.to_uppercase()),
                ));
            }
        }
        if let Some(enc) = req.headers().get(header::CONTENT_ENCODING).and_then(|v| v.to_str().ok()) {
            if !enc.eq_ignore_ascii_case("identity") {
                return Err(html_error(
                    StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    &format!("UnsupportedMediaTypeError: unsupported content encoding \"{enc}\""),
                ));
            }
        }

        let bytes = match axum::body::to_bytes(Body::new(req.into_body()), BODY_LIMIT).await {
            Ok(b) => b,
            Err(_) => {
                return Err(html_error(StatusCode::PAYLOAD_TOO_LARGE, "PayloadTooLargeError: request entity too large"))
            }
        };

        match kind {
            Kind::Json => parse_json(&bytes).map(JsBody).map_err(|e| html_error(StatusCode::BAD_REQUEST, &e)),
            Kind::Form => Ok(JsBody(parse_form(&bytes))),
        }
    }
}

fn parse_json(bytes: &[u8]) -> Result<Value, String> {
    if bytes.is_empty() {
        return Ok(Value::Object(Map::new()));
    }
    let first = bytes.iter().find(|b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r'));
    match first {
        Some(b'{') | Some(b'[') => {}
        Some(_) => return Err("SyntaxError: JSON body must be an object or array (strict mode)".into()),
        None => return Err("SyntaxError: Unexpected end of JSON input".into()),
    }
    serde_json::from_slice(bytes).map_err(|e| format!("SyntaxError: {e}"))
}

/// qs-style nested form parsing (extended: true). Indices up to 20 become arrays, as in qs.
pub fn parse_form(bytes: &[u8]) -> Value {
    let mut root = Map::new();
    for (key, value) in form_urlencoded::parse(bytes) {
        let segments = split_key(&key);
        insert(&mut root, &segments, Value::String(value.into_owned()));
    }
    let mut v = Value::Object(root);
    compact_arrays(&mut v);
    v
}

/// `a[b][]` -> ["a", "b", ""]; a key without brackets is one segment.
fn split_key(key: &str) -> Vec<String> {
    let Some(open) = key.find('[').filter(|&i| i > 0) else { return vec![key.to_string()] };
    let mut segs = vec![key[..open].to_string()];
    let mut rest = &key[open..];
    while let Some(stripped) = rest.strip_prefix('[') {
        let Some(close) = stripped.find(']') else { break };
        segs.push(stripped[..close].to_string());
        rest = &stripped[close + 1..];
    }
    segs
}

fn insert(map: &mut Map<String, Value>, segs: &[String], value: Value) {
    let mut key = segs[0].clone();
    if key.is_empty() {
        // `[]`: append, keyed by position until arrays are compacted.
        key = map.len().to_string();
    }
    if segs.len() == 1 {
        match map.get_mut(&key) {
            // Repeated keys collect into an array: a=1&a=2 -> ["1", "2"].
            Some(Value::Array(items)) => items.push(value),
            Some(existing) => *existing = Value::Array(vec![existing.take(), value]),
            None => {
                map.insert(key, value);
            }
        }
        return;
    }
    let child = map.entry(key).or_insert_with(|| Value::Object(Map::new()));
    if !child.is_object() {
        *child = Value::Object(Map::new());
    }
    insert(child.as_object_mut().unwrap(), &segs[1..], value);
}

fn compact_arrays(v: &mut Value) {
    match v {
        Value::Object(map) => {
            for child in map.values_mut() {
                compact_arrays(child);
            }
            let indices: Option<Vec<usize>> =
                map.keys().map(|k| k.parse::<usize>().ok().filter(|&i| i <= 20 && k == &i.to_string())).collect();
            if let Some(mut idx) = indices.filter(|i| !i.is_empty()) {
                idx.sort_unstable();
                let items = idx.iter().map(|i| map.get(&i.to_string()).cloned().unwrap_or(Value::Null)).collect();
                *v = Value::Array(items);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(compact_arrays),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn forms_nest_like_qs() {
        assert_eq!(parse_form(b"cameras=16&codec=H.264"), json!({"cameras": "16", "codec": "H.264"}));
        assert_eq!(
            parse_form(b"messages[0][role]=user&messages[0][content]=hi+there"),
            json!({"messages": [{"role": "user", "content": "hi there"}]})
        );
        assert_eq!(parse_form(b"a[]=1&a[]=2"), json!({"a": ["1", "2"]}));
        assert_eq!(parse_form(b"a=1&a=2"), json!({"a": ["1", "2"]}));
    }

    #[test]
    fn json_strict_mode() {
        assert_eq!(parse_json(b"").unwrap(), json!({}));
        assert!(parse_json(b"\"text\"").is_err());
        assert!(parse_json(b"{bad").is_err());
        assert_eq!(parse_json(b" [1]").unwrap(), json!([1]));
    }
}
