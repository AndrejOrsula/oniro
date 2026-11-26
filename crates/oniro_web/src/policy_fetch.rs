//! Same-origin browser loading for exported policy artifacts.

use js_sys::{JSON, Reflect};
use wasm_bindgen::{JsCast as _, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    ReadableStreamDefaultReader, Request, RequestInit, RequestMode, RequestRedirect, Response, Url,
};

/// Upper bound on a fetched policy manifest.
const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;
/// Upper bound on fetched policy weights; exported browser actors are a few hundred KiB.
const MAX_WEIGHTS_BYTES: u64 = 64 * 1024 * 1024;

/// Fetch a policy manifest and its weights from the page's origin, then validate them in `oniro`.
///
/// Relative `manifest_url` values resolve against the current page URL. The manifest's weights
/// filename resolves against the final manifest URL. Fetch redirects are disabled and both
/// requested and reported response URLs are checked against the page origin.
///
/// # Errors
///
/// Returns an error when the page URL is unavailable, either URL is invalid or outside the page's
/// origin, either request fails, the manifest is malformed, or the policy artifact fails validation.
pub async fn load_policy_from_url(manifest_url: &str) -> Result<oniro::LoadedPolicy, String> {
    let window = web_sys::window().ok_or_else(|| "browser window is unavailable".to_string())?;
    let location = window.location();
    let page_url = location
        .href()
        .map_err(|error| format!("could not read page URL: {}", js_error(&error)))?;
    let page_origin = location
        .origin()
        .map_err(|error| format!("could not read page origin: {}", js_error(&error)))?;

    let manifest_url = resolve_url(manifest_url, Some(&page_url), &page_origin)?;
    let (manifest_bytes, final_manifest_url) =
        fetch_same_origin(&window, &manifest_url, &page_origin, MAX_MANIFEST_BYTES).await?;
    let manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes)
        .map_err(|error| format!("invalid policy manifest JSON: {error}"))?;
    let weights_name = manifest
        .get("weights")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| "policy manifest weights filename is missing".to_string())?;
    if !oniro_web_ui::is_plain_weights_file_name(weights_name) {
        return Err("policy weights must name one .safetensors file".into());
    }
    let weights_url = resolve_url(weights_name, Some(&final_manifest_url), &page_origin)?;
    let (weights, _) =
        fetch_same_origin(&window, &weights_url, &page_origin, MAX_WEIGHTS_BYTES).await?;

    oniro::LoadedPolicy::from_bytes(&manifest_bytes, &weights)
        .map_err(|error| format!("invalid policy artifact: {error}"))
}

fn resolve_url(input: &str, base: Option<&str>, origin: &str) -> Result<String, String> {
    let url = match base {
        Some(base) => Url::new_with_base(input, base),
        None => Url::new(input),
    }
    .map_err(|error| format!("invalid policy URL: {}", js_error(&error)))?;
    check_url(&url, origin)?;
    Ok(url.href())
}

fn check_url(url: &Url, origin: &str) -> Result<(), String> {
    if !matches!(url.protocol().as_str(), "http:" | "https:") {
        return Err("policy URLs must use HTTP or HTTPS".into());
    }
    if !url.username().is_empty() || !url.password().is_empty() {
        return Err("policy URLs cannot contain credentials".into());
    }
    if url.origin() != origin {
        return Err("policy URL must have the page's origin".into());
    }
    Ok(())
}

async fn fetch_same_origin(
    window: &web_sys::Window,
    url: &str,
    origin: &str,
    max_bytes: u64,
) -> Result<(Vec<u8>, String), String> {
    let requested =
        Url::new(url).map_err(|error| format!("invalid policy URL: {}", js_error(&error)))?;
    check_url(&requested, origin)?;

    let options = RequestInit::new();
    options.set_mode(RequestMode::SameOrigin);
    options.set_redirect(RequestRedirect::Error);
    let request = Request::new_with_str_and_init(url, &options)
        .map_err(|error| format!("could not create policy request: {}", js_error(&error)))?;
    let response_value = JsFuture::from(window.fetch_with_request(&request))
        .await
        .map_err(|error| format!("policy fetch failed: {}", js_error(&error)))?;
    let response: Response = response_value
        .dyn_into()
        .map_err(|_| "policy fetch returned a non-response value".to_string())?;
    if !response.ok() {
        return Err(format!(
            "policy fetch returned HTTP status {}",
            response.status()
        ));
    }
    let final_url = response.url();
    if final_url.is_empty() {
        return Err("policy response did not report its final URL".into());
    }
    let final_url_parsed = Url::new(&final_url)
        .map_err(|error| format!("invalid policy response URL: {}", js_error(&error)))?;
    check_url(&final_url_parsed, origin)?;

    // Refuse a declared oversized body before reading it; the streamed read below enforces the
    // cap for responses without a usable Content-Length.
    let declared = response
        .headers()
        .get("content-length")
        .ok()
        .flatten()
        .and_then(|length| length.trim().parse::<u64>().ok());
    if declared.is_some_and(|length| length > max_bytes) {
        return Err(format!("policy response exceeds {max_bytes} bytes"));
    }
    let bytes = read_capped(&response, max_bytes).await?;
    Ok((bytes, final_url))
}

/// Read a response body chunk by chunk, cancelling the stream once it passes `max_bytes`.
async fn read_capped(response: &Response, max_bytes: u64) -> Result<Vec<u8>, String> {
    let Some(body) = response.body() else {
        return Ok(Vec::new());
    };
    let reader: ReadableStreamDefaultReader = body.get_reader().unchecked_into();
    let mut bytes = Vec::new();
    loop {
        let chunk = JsFuture::from(reader.read())
            .await
            .map_err(|error| format!("could not read policy response: {}", js_error(&error)))?;
        let done = Reflect::get(&chunk, &JsValue::from_str("done"))
            .ok()
            .and_then(|done| done.as_bool())
            .unwrap_or(true);
        if done {
            return Ok(bytes);
        }
        let value = Reflect::get(&chunk, &JsValue::from_str("value"))
            .map_err(|error| format!("could not read policy response: {}", js_error(&error)))?;
        let value: js_sys::Uint8Array = value
            .dyn_into()
            .map_err(|_| "policy response chunk is not a byte array".to_string())?;
        let total = u64::try_from(bytes.len())
            .unwrap_or(u64::MAX)
            .saturating_add(u64::from(value.length()));
        if total > max_bytes {
            // Best effort: the error below is returned whether or not the cancel settles.
            let _ = reader.cancel();
            return Err(format!("policy response exceeds {max_bytes} bytes"));
        }
        bytes.extend(value.to_vec());
    }
}

#[must_use]
fn js_error(value: &JsValue) -> String {
    value
        .as_string()
        .or_else(|| {
            JSON::stringify(value)
                .ok()
                .and_then(|text| text.as_string())
        })
        .unwrap_or_else(|| "unknown browser error".into())
}
