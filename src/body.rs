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
            Kind::Form => parse_form(&bytes).map(JsBody).map_err(|e| e.response()),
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

/// body-parser's limits for extended forms. They also bound the recursion in `insert` and `compact_arrays`.
const PARAMETER_LIMIT: usize = 1000;
const DEPTH_LIMIT: usize = 32;

#[derive(Debug, PartialEq)]
pub enum FormError {
    /// More than 1000 `&`-separated parameters: 413 in Express.
    TooManyParameters,
    /// A key nested deeper than 32 brackets: 400 in Express.
    TooDeep,
}

impl FormError {
    fn response(&self) -> Response {
        match self {
            FormError::TooManyParameters => {
                html_error(StatusCode::PAYLOAD_TOO_LARGE, "PayloadTooLargeError: too many parameters")
            }
            FormError::TooDeep => html_error(StatusCode::BAD_REQUEST, "BadRequestError: The input exceeded the depth"),
        }
    }
}

/// qs-style nested form parsing as body-parser configured it (extended: true): `a[b]=1`, `a[]=1`, `a[0]=1`, with
/// indices below max(100, parameter count) becoming arrays. Simpler than qs where one name is used with
/// conflicting shapes (`a=1&a[b]=2`, `a[]=1&a=2`); the chat page only ever sends JSON.
pub fn parse_form(bytes: &[u8]) -> Result<Value, FormError> {
    if bytes.is_empty() {
        return Ok(Value::Object(Map::new()));
    }
    let parameter_count = bytes.iter().filter(|b| **b == b'&').count() + 1;
    if parameter_count > PARAMETER_LIMIT {
        return Err(FormError::TooManyParameters);
    }
    let array_limit = parameter_count.max(100);
    let mut root = Map::new();
    for (key, value) in form_urlencoded::parse(bytes) {
        if key.is_empty() {
            continue;
        }
        let segments = split_key(&key)?;
        if let Some(at) = segments.iter().position(|s| s == "__proto__") {
            // qs never sets a `__proto__` key, but still creates the objects leading to it.
            if !segments[..at].iter().any(String::is_empty) {
                let mut map = &mut root;
                for seg in &segments[..at] {
                    match map.entry(seg.clone()).or_insert_with(|| Value::Object(Map::new())) {
                        Value::Object(next) => map = next,
                        _ => break,
                    }
                }
            }
            continue;
        }
        insert(&mut root, &segments, Value::String(value.into_owned()));
    }
    // The body itself stays an object; only values inside it become arrays.
    for child in root.values_mut() {
        compact_arrays(child, array_limit);
    }
    Ok(Value::Object(root))
}

/// qs key splitting: `a[b][]` -> ["a", "b", ""]. Bracket groups are balanced (`a[[x]]` -> ["a", "[x]"]), text
/// between groups is skipped, an unterminated group keeps the rest as one literal segment, and more than
/// 32 groups is an error (body-parser's depth with qs's strictDepth).
fn split_key(key: &str) -> Result<Vec<String>, FormError> {
    let Some(first) = key.find('[') else { return Ok(vec![key.to_string()]) };
    let bytes = key.as_bytes();
    let mut segs = Vec::new();
    if first > 0 {
        segs.push(key[..first].to_string());
    }
    let mut open = Some(first);
    let mut groups = 0;
    while let Some(start) = open {
        if groups == DEPTH_LIMIT {
            return Err(FormError::TooDeep);
        }
        let mut level = 0usize;
        let close = (start..bytes.len()).find(|&i| {
            match bytes[i] {
                b'[' => level += 1,
                b']' => level -= 1,
                _ => {}
            }
            level == 0
        });
        let Some(close) = close else {
            segs.push(key[start..].to_string());
            return Ok(segs);
        };
        segs.push(key[start + 1..close].to_string());
        groups += 1;
        open = key[close + 1..].find('[').map(|p| close + 1 + p);
    }
    Ok(segs)
}

fn insert(map: &mut Map<String, Value>, segs: &[String], value: Value) {
    let mut key = segs[0].clone();
    if key.is_empty() {
        // `[]`: append, keyed by position until arrays are compacted. qs merges a nested `[][x]` into the first
        // element when that is an object, so `a[][b]=1&a[][c]=2` gives [{"b": "1", "c": "2"}].
        let merge_into_first = segs.len() > 1 && map.get("0").is_some_and(Value::is_object);
        key = if merge_into_first { "0".to_string() } else { map.len().to_string() };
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

fn compact_arrays(v: &mut Value, array_limit: usize) {
    match v {
        Value::Object(map) => {
            for child in map.values_mut() {
                compact_arrays(child, array_limit);
            }
            let indices: Option<Vec<usize>> = map
                .keys()
                .map(|k| k.parse::<usize>().ok().filter(|&i| i < array_limit && k == &i.to_string()))
                .collect();
            if let Some(mut idx) = indices.filter(|i| !i.is_empty()) {
                idx.sort_unstable();
                let items = idx.iter().map(|i| map.get(&i.to_string()).cloned().unwrap_or(Value::Null)).collect();
                *v = Value::Array(items);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|item| compact_arrays(item, array_limit)),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn form(body: &str) -> Value {
        parse_form(body.as_bytes()).unwrap()
    }

    #[test]
    fn forms_nest_like_qs() {
        assert_eq!(form("cameras=16&codec=H.264"), json!({"cameras": "16", "codec": "H.264"}));
        assert_eq!(
            form("messages[0][role]=user&messages[0][content]=hi+there"),
            json!({"messages": [{"role": "user", "content": "hi there"}]})
        );
        assert_eq!(form("a[]=1&a[]=2"), json!({"a": ["1", "2"]}));
        assert_eq!(form("a=1&a=2"), json!({"a": ["1", "2"]}));
        assert_eq!(form("a[99]=x"), json!({"a": ["x"]}));
        assert_eq!(form("a[100]=x"), json!({"a": {"100": "x"}}));
        assert_eq!(form("[]=1"), json!({"0": "1"}));
        assert_eq!(form("[x]=1"), json!({"x": "1"}));
        assert_eq!(form("a[b]junk[c]=1"), json!({"a": {"b": {"c": "1"}}}));
        assert_eq!(form("a[[b]]=1"), json!({"a": {"[b]": "1"}}));
        assert_eq!(form("a[b=1"), json!({"a": {"[b": "1"}}));
        assert_eq!(form("__proto__[x]=1&a[__proto__]=2&b=3"), json!({"a": {}, "b": "3"}));
        assert_eq!(form("a[][b]=1&a[][c]=2"), json!({"a": [{"b": "1", "c": "2"}]}));
        assert_eq!(form("=x&a=1"), json!({"a": "1"}));
        assert_eq!(form(""), json!({}));
    }

    #[test]
    fn form_limits_match_body_parser() {
        let key = |depth: usize| format!("a{}", "[x]".repeat(depth));
        assert!(parse_form(format!("{}=1", key(32)).as_bytes()).is_ok());
        assert_eq!(parse_form(format!("{}=1", key(33)).as_bytes()), Err(FormError::TooDeep));
        // A 2 MB key used to recurse once per bracket and overflow the stack.
        assert_eq!(parse_form(format!("{}=1", key(600_000)).as_bytes()), Err(FormError::TooDeep));

        let params = |n: usize| (0..n).map(|i| format!("p{i}=1")).collect::<Vec<_>>().join("&");
        assert!(parse_form(params(1000).as_bytes()).is_ok());
        assert_eq!(parse_form(params(1001).as_bytes()), Err(FormError::TooManyParameters));
        assert_eq!(parse_form("&".repeat(1000).as_bytes()), Err(FormError::TooManyParameters));
    }

    #[test]
    fn json_strict_mode() {
        assert_eq!(parse_json(b"").unwrap(), json!({}));
        assert!(parse_json(b"\"text\"").is_err());
        assert!(parse_json(b"{bad").is_err());
        assert_eq!(parse_json(b" [1]").unwrap(), json!([1]));
    }
}
