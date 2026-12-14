//! Small JavaScript-semantics helpers, so the Rust port returns exactly what the Express app returned:
//! `Number(x)`, truthiness, `String(x)`, `Number.prototype.toFixed`, and JavaScript's `\s` class.

use serde_json::Value;

/// JavaScript's `\s` (WhiteSpace + LineTerminator). Rust's Unicode `\s` differs: it adds U+0085 and lacks U+FEFF.
pub const JS_WS: &str =
    r"[\t\n\x0B\x0C\r \u{00A0}\u{1680}\u{2000}-\u{200A}\u{2028}\u{2029}\u{202F}\u{205F}\u{3000}\u{FEFF}]";

fn is_js_ws(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\u{0B}' | '\u{0C}' | '\r' | ' ' | '\u{00A0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200A}' | '\u{2028}' | '\u{2029}' | '\u{202F}' | '\u{205F}' | '\u{3000}' | '\u{FEFF}'
    )
}

/// JavaScript truthiness of a JSON value (`undefined` is represented by `None`).
pub fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|f| f != 0.0 && !f.is_nan()).unwrap_or(true),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(_)) | Some(Value::Object(_)) => true,
    }
}

/// `Number(s)` for a string (StringToNumber).
pub fn string_to_number(s: &str) -> f64 {
    let t = s.trim_matches(is_js_ws);
    if t.is_empty() {
        return 0.0;
    }
    match t {
        "Infinity" | "+Infinity" => return f64::INFINITY,
        "-Infinity" => return f64::NEG_INFINITY,
        _ => {}
    }
    for (prefix, radix) in [("0x", 16), ("0X", 16), ("0o", 8), ("0O", 8), ("0b", 2), ("0B", 2)] {
        if let Some(digits) = t.strip_prefix(prefix) {
            if digits.is_empty() || !digits.chars().all(|c| c.is_digit(radix)) {
                return f64::NAN;
            }
            return digits.chars().fold(0.0, |acc, c| acc * radix as f64 + c.to_digit(radix).unwrap() as f64);
        }
    }
    // Decimal literal only: Rust also accepts "inf"/"nan"/"infinity", JavaScript does not.
    let body = t.strip_prefix(['+', '-']).unwrap_or(t);
    let valid = !body.is_empty()
        && body.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '+' | '-'))
        && body.chars().next().is_some_and(|c| c.is_ascii_digit() || c == '.');
    if !valid {
        return f64::NAN;
    }
    t.parse::<f64>().unwrap_or(f64::NAN)
}

/// `Number(v)` for a JSON value (`None` = `undefined`).
pub fn to_number(v: Option<&Value>) -> f64 {
    match v {
        None => f64::NAN,
        Some(Value::Null) => 0.0,
        Some(Value::Bool(b)) => f64::from(u8::from(*b)),
        Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        Some(Value::String(s)) => string_to_number(s),
        Some(arr @ Value::Array(_)) => string_to_number(&to_js_string(arr)),
        Some(Value::Object(_)) => f64::NAN,
    }
}

/// `Number(v) || fallback`: NaN and 0 fall back.
pub fn number_or(v: Option<&Value>, fallback: f64) -> f64 {
    let n = to_number(v);
    if n == 0.0 || n.is_nan() {
        fallback
    } else {
        n
    }
}

/// `String(n)` for a number (shortest round-trip digits, no trailing ".0").
pub fn number_to_string(n: f64) -> String {
    if n.is_nan() {
        "NaN".into()
    } else if n.is_infinite() {
        if n > 0.0 {
            "Infinity".into()
        } else {
            "-Infinity".into()
        }
    } else if n == 0.0 {
        "0".into()
    } else {
        // Number::toString (ECMA-262 6.1.6.1.20): the shortest round-trip digits, written in plain
        // notation for exponents -7 < e < 21 and as e.g. "2.16e+21" / "1e-7" outside that range.
        let sci = format!("{:e}", n.abs());
        let (mantissa, exp) = sci.split_once('e').unwrap();
        let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
        let k = digits.len() as i32;
        let point = exp.parse::<i32>().unwrap() + 1;
        let mut out = String::from(if n < 0.0 { "-" } else { "" });
        if k <= point && point <= 21 {
            out.push_str(&digits);
            out.push_str(&"0".repeat((point - k) as usize));
        } else if 0 < point && point <= 21 {
            out.push_str(&digits[..point as usize]);
            out.push('.');
            out.push_str(&digits[point as usize..]);
        } else if -6 < point && point <= 0 {
            out.push_str("0.");
            out.push_str(&"0".repeat((-point) as usize));
            out.push_str(&digits);
        } else {
            out.push_str(&digits[..1]);
            if k > 1 {
                out.push('.');
                out.push_str(&digits[1..]);
            }
            out.push('e');
            out.push(if point > 0 { '+' } else { '-' });
            out.push_str(&(point - 1).abs().to_string());
        }
        out
    }
}

/// `String(v)` for a JSON value.
pub fn to_js_string(v: &Value) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.as_f64().map(number_to_string).unwrap_or_else(|| n.to_string()),
        Value::String(s) => s.clone(),
        Value::Array(items) => items
            .iter()
            .map(|i| if i.is_null() { String::new() } else { to_js_string(i) })
            .collect::<Vec<_>>()
            .join(","),
        Value::Object(_) => "[object Object]".into(),
    }
}

/// A number as JSON the way `JSON.stringify` writes it: integers without ".0", non-finite as null.
pub fn num_value(n: f64) -> Value {
    // JSON.stringify writes integral values below 1e21 with all their digits; i64/u64 cover them up to 2^64.
    if n.is_finite() && n.fract() == 0.0 && n.abs() < 9_223_372_036_854_775_808.0 {
        Value::from(n as i64)
    } else if n.is_finite() && n.fract() == 0.0 && (0.0..18_446_744_073_709_551_616.0).contains(&n) {
        Value::from(n as u64)
    } else {
        serde_json::Number::from_f64(n).map(Value::Number).unwrap_or(Value::Null)
    }
}

/// `Number.prototype.toFixed(digits)`: rounds the exact binary value half away from zero
/// (Rust's `{:.N}` rounds exact ties to even, e.g. 0.125 -> "0.12" where JavaScript gives "0.13").
pub fn to_fixed(x: f64, digits: usize) -> String {
    if !x.is_finite() {
        return number_to_string(x);
    }
    if x.abs() >= 1e21 {
        return number_to_string(x);
    }
    // 1100 fractional digits is the exact decimal expansion of any f64.
    let exact = format!("{:.1100}", x.abs());
    let (int_part, frac_part) = exact.split_once('.').unwrap();
    let mut digits_vec: Vec<u8> = int_part.bytes().chain(frac_part.bytes().take(digits)).map(|b| b - b'0').collect();
    let round_up = frac_part.as_bytes()[digits] >= b'5';
    if round_up {
        let mut i = digits_vec.len();
        loop {
            if i == 0 {
                digits_vec.insert(0, 1);
                break;
            }
            i -= 1;
            if digits_vec[i] == 9 {
                digits_vec[i] = 0;
            } else {
                digits_vec[i] += 1;
                break;
            }
        }
    }
    let int_len = digits_vec.len() - digits;
    let mut out = String::with_capacity(digits_vec.len() + 2);
    // JavaScript keeps the sign of any negative input: (-0.04).toFixed(1) === "-0.0" (but -0 is not < 0).
    if x < 0.0 {
        out.push('-');
    }
    for d in &digits_vec[..int_len] {
        out.push((b'0' + d) as char);
    }
    if digits > 0 {
        out.push('.');
        for d in &digits_vec[int_len..] {
            out.push((b'0' + d) as char);
        }
    }
    out
}

/// `str.split(/(\s+|\n)/)`: pieces with the whitespace separators kept (always at least one piece).
pub fn split_keep_whitespace(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_ws = false;
    for c in text.chars() {
        let ws = is_js_ws(c);
        if ws != in_ws {
            // Leading whitespace yields an empty first piece, exactly like JavaScript.
            out.push(std::mem::take(&mut cur));
            in_ws = ws;
        }
        cur.push(c);
    }
    if in_ws {
        // The separator is pushed; a trailing empty string follows it.
        out.push(cur);
        out.push(String::new());
    } else {
        out.push(cur);
    }
    out
}

/// `obj[key]` for JSON (arrays accept numeric string keys like `"0"`).
pub fn get<'a>(v: Option<&'a Value>, key: &str) -> Option<&'a Value> {
    match v? {
        Value::Object(m) => m.get(key),
        Value::Array(a) => key.parse::<usize>().ok().and_then(|i| a.get(i)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn to_fixed_matches_javascript() {
        assert_eq!(to_fixed(0.125, 2), "0.13"); // exact tie: away from zero
        assert_eq!(to_fixed(1.005, 2), "1.00"); // 1.005 is really 1.00499999...
        assert_eq!(to_fixed(345.6, 1), "345.6");
        assert_eq!(to_fixed(2.0, 2), "2.00");
        assert_eq!(to_fixed(9.995, 2), "9.99");
        assert_eq!(to_fixed(9.9951, 2), "10.00");
        assert_eq!(to_fixed(0.0, 1), "0.0");
        assert_eq!(to_fixed(-0.04, 1), "-0.0");
        assert_eq!(to_fixed(-0.0, 1), "0.0");
        assert_eq!(to_fixed(-1.25, 1), "-1.3");
        assert_eq!(to_fixed(f64::INFINITY, 2), "Infinity");
        assert_eq!(to_fixed(0.5, 0), "1");
    }

    #[test]
    fn number_to_string_matches_javascript() {
        for (n, s) in [
            (32.0, "32"),
            (-0.5, "-0.5"),
            (10.125, "10.125"),
            (1e20, "100000000000000000000"),
            (2.16e21, "2.16e+21"),
            (1e21, "1e+21"),
            (-2.10935390625e25, "-2.10935390625e+25"),
            (0.000001, "0.000001"),
            (1.5e-7, "1.5e-7"),
            (123456.789, "123456.789"),
        ] {
            assert_eq!(number_to_string(n), s);
        }
        assert_eq!(to_fixed(2.16e21, 2), "2.16e+21");
    }

    #[test]
    fn number_conversion_matches_javascript() {
        assert_eq!(to_number(Some(&json!("32"))), 32.0);
        assert_eq!(to_number(Some(&json!(" 12 "))), 12.0);
        assert_eq!(to_number(Some(&json!("0x10"))), 16.0);
        assert_eq!(to_number(Some(&json!("1e2"))), 100.0);
        assert_eq!(to_number(Some(&json!(""))), 0.0);
        assert!(to_number(Some(&json!("abc"))).is_nan());
        assert!(to_number(Some(&json!("inf"))).is_nan());
        assert_eq!(to_number(Some(&json!("Infinity"))), f64::INFINITY);
        assert_eq!(to_number(Some(&json!([5]))), 5.0);
        assert_eq!(to_number(Some(&json!([]))), 0.0);
        assert!(to_number(Some(&json!([1, 2]))).is_nan());
        assert_eq!(to_number(Some(&json!(true))), 1.0);
        assert_eq!(to_number(Some(&Value::Null)), 0.0);
        assert!(to_number(None).is_nan());
        assert!(to_number(Some(&json!({}))).is_nan());
        assert_eq!(number_or(Some(&json!("abc")), 16.0), 16.0);
    }

    #[test]
    fn split_keeps_separators_like_javascript() {
        assert_eq!(split_keep_whitespace("a b"), vec!["a", " ", "b"]);
        assert_eq!(split_keep_whitespace(" a"), vec!["", " ", "a"]);
        assert_eq!(split_keep_whitespace("a "), vec!["a", " ", ""]);
        assert_eq!(split_keep_whitespace(""), vec![""]);
        assert_eq!(split_keep_whitespace("x\n\ny z"), vec!["x", "\n\n", "y", " ", "z"]);
    }
}
