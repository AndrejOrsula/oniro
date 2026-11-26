use std::fmt;

use super::playground_backend::RunOptions;

/// A URL-driven autostart request, parsed from `window.location.search` by the binary crate and
/// applied on the app's first frame.
///
/// It selects the algo/env, overrides any given config knob, and clicks Train once. This is an
/// unattended launch contract, not performance evidence by itself. Every field is optional; unset
/// knobs keep the per-algo defaults. Only produced when the query carries `go=1`; malformed or
/// duplicate input is carried as a typed rejection.
#[derive(Clone, Debug, Default)]
pub struct Autostart {
    /// Algorithm registry selector from the `algo` query parameter.
    pub algo: Option<String>,
    /// Environment selector from the `env` query parameter.
    pub env: Option<String>,
    /// Random-number-generator seed from the `seed` query parameter.
    pub seed: Option<u64>,
    /// Target update count from the `iters` query parameter.
    pub iterations: Option<usize>,
    /// Parallel collection width from the `envs` query parameter.
    pub num_envs: Option<usize>,
    /// Number of rendered lanes from the `lanes` query parameter.
    pub shown_lanes: Option<usize>,
    /// Whether resident phase timing is enabled by the `measure` parameter.
    pub measure: Option<bool>,
    /// Root-relative URL of an exported draft policy. Root-relative paths stay on this origin.
    pub policy_url: Option<String>,
    /// Enter the policy watch view after loading the artifact.
    pub watch: Option<bool>,
    /// A syntactically invalid query is carried to the app instead of being dropped, so the shared
    /// app rejects the link without selecting another run.
    pub error: Option<AutostartError>,
}

/// Accept only a same-origin root-relative policy URL with no path traversal or URL authority.
///
/// The value must carry no percent-encoding: a `policy` query value arrives here after its one
/// decode, so a `%XX` sequence still in it was encoded twice (`%252e` arrives as `%2e`), and the
/// browser's URL parser or the server could decode it again into a `.`/`..` segment, a `/` or a
/// `\`.
#[must_use]
pub fn is_same_origin_policy_url(value: &str) -> bool {
    value.starts_with('/')
        && !value.starts_with("//")
        && !value.contains('\\')
        && !value.contains('#')
        && !value.bytes().any(|byte| byte.is_ascii_control())
        && !value.contains(':')
        && !value
            .split(['?', '/'])
            .any(|part| part == "." || part == "..")
        && !value.as_bytes().windows(3).any(|window| {
            matches!(window, [b'%', high, low] if high.is_ascii_hexdigit() && low.is_ascii_hexdigit())
        })
}

/// Whether a policy manifest's `weights` entry names one `.safetensors` file beside the manifest.
///
/// The name must be non-empty, not `.` or `..`, and free of path separators, percent escapes,
/// queries, fragments and control characters, so resolving it against the manifest URL cannot
/// leave the manifest's directory. The manifest is fetched page input; the loader refuses any other
/// value with a visible error.
#[must_use]
pub fn is_plain_weights_file_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains(['/', '\\', '%', '?', '#'])
        && !name.bytes().any(|byte| byte.is_ascii_control())
        && name.ends_with(".safetensors")
}

/// Typed failures from the browser's small URL contract.
///
/// Capability failures (an algorithm/env pair not offered by a backend) are checked by
/// [`crate::PlaygroundApp`], because this crate deliberately does not depend on
/// either backend's roster.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[must_use]
pub enum AutostartError {
    /// A query pair has no parameter name.
    EmptyKey,
    /// An algorithm or environment selector was present without a value.
    MissingValue {
        /// Name of the parameter that needs a value.
        key: String,
    },
    /// A parameter's value could not be parsed or violates its accepted format.
    InvalidValue {
        /// Name of the parameter with the invalid value.
        key: String,
        /// Decoded input that failed validation.
        value: String,
    },
    /// A parameter occurs more than once.
    DuplicateKey {
        /// Name of the later occurrence that duplicated an earlier parameter.
        key: String,
    },
    /// The query contains an unsupported parameter.
    UnknownKey {
        /// Name of the unsupported parameter.
        key: String,
    },
    /// A query component has malformed percent escapes or is not decoded UTF-8.
    InvalidEncoding {
        /// Raw query component that could not be decoded.
        component: String,
    },
    /// Run parameters were supplied without opting in through `go` set to `1` or `true`.
    RequiresOptIn,
}

impl fmt::Display for AutostartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyKey => f.write_str("query contains an empty key"),
            Self::MissingValue { key } => write!(f, "query key {key:?} needs a value"),
            Self::InvalidValue { key, value } => {
                write!(f, "query key {key:?} has invalid value {value:?}")
            }
            Self::DuplicateKey { key } => write!(f, "query key {key:?} appears more than once"),
            Self::UnknownKey { key } => write!(f, "query key {key:?} is not supported"),
            Self::InvalidEncoding { component } => {
                write!(
                    f,
                    "query component {component:?} is not valid percent-encoded UTF-8"
                )
            }
            Self::RequiresOptIn => f.write_str("experiment parameters require go=1"),
        }
    }
}

/// Structurally parsed `location.search` state.
///
/// Measurement is carried inside the exact autostart request, and smoothness is present only for a
/// syntactically valid autostart request, so neither can be detached from a rejected query and
/// armed globally.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct ParsedBrowserRequest {
    /// Parsed URL launch, including any typed rejection; absent when no launch is requested.
    pub autostart: Option<Autostart>,
    /// Request-scoped options, present only when an autostart request is valid.
    pub options: Option<RunOptions>,
}

fn decode_query_component(component: &str) -> Result<String, AutostartError> {
    #[must_use]
    const fn hex(byte: u8) -> Option<u8> {
        match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            b'A'..=b'F' => Some(byte - b'A' + 10),
            _ => None,
        }
    }

    let bytes = component.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'+' => {
                decoded.push(b' ');
                index += 1;
            }
            b'%' => {
                let Some((high, low)) = bytes.get(index + 1).zip(bytes.get(index + 2)) else {
                    return Err(AutostartError::InvalidEncoding {
                        component: component.to_string(),
                    });
                };
                let Some(value) = hex(*high).zip(hex(*low)).map(|(high, low)| high * 16 + low)
                else {
                    return Err(AutostartError::InvalidEncoding {
                        component: component.to_string(),
                    });
                };
                decoded.push(value);
                index += 3;
            }
            byte => {
                decoded.push(byte);
                index += 1;
            }
        }
    }
    String::from_utf8(decoded).map_err(|_| AutostartError::InvalidEncoding {
        component: component.to_string(),
    })
}

fn record_query_error(slot: &mut Option<AutostartError>, error: AutostartError) {
    if slot.is_none() {
        *slot = Some(error);
    }
}

/// Parse `location.search` into the autostart request and its options, including smoothness
/// separately from resident phase timing.
#[must_use]
pub fn parse_browser_request(query: &str) -> ParsedBrowserRequest {
    let (autostart, smoothness) = parse_query(query);
    let options = autostart
        .as_ref()
        .filter(|request| request.error.is_none())
        .map(|_| RunOptions { smoothness });
    ParsedBrowserRequest { autostart, options }
}

/// The autostart request (absent when no launch is requested) and the smoothness flag.
#[expect(
    clippy::too_many_lines,
    reason = "one pass decodes and validates every query key"
)]
#[must_use]
fn parse_query(query: &str) -> (Option<Autostart>, bool) {
    let q = query.strip_prefix('?').unwrap_or(query);
    if q.is_empty() {
        return (None, false);
    }
    let mut a = Autostart::default();
    let mut go = false;
    let mut smoothness = false;
    let mut experiment_key_seen = false;
    let mut seen = Vec::<String>::new();

    for pair in q.split('&') {
        if pair.is_empty() {
            record_query_error(&mut a.error, AutostartError::EmptyKey);
            continue;
        }
        let (raw_key, raw_value) = pair.split_once('=').unwrap_or((pair, ""));
        let k = match decode_query_component(raw_key) {
            Ok(key) => key,
            Err(error) => {
                record_query_error(&mut a.error, error);
                continue;
            }
        };
        let v = match decode_query_component(raw_value) {
            Ok(value) => value,
            Err(error) => {
                record_query_error(&mut a.error, error);
                continue;
            }
        };
        if k.is_empty() {
            record_query_error(&mut a.error, AutostartError::EmptyKey);
            continue;
        }
        let known = matches!(
            k.as_str(),
            "algo"
                | "env"
                | "seed"
                | "iters"
                | "envs"
                | "lanes"
                | "go"
                | "measure"
                | "smoothness"
                | "policy"
                | "watch"
        );
        if !known {
            record_query_error(&mut a.error, AutostartError::UnknownKey { key: k.clone() });
            continue;
        }
        if seen.contains(&k) {
            record_query_error(
                &mut a.error,
                AutostartError::DuplicateKey { key: k.clone() },
            );
            continue;
        }
        seen.push(k.clone());

        match k.as_str() {
            "algo" | "env" => {
                experiment_key_seen = true;
                if v.is_empty() {
                    record_query_error(
                        &mut a.error,
                        AutostartError::MissingValue { key: k.clone() },
                    );
                } else if k == "algo" {
                    a.algo = Some(v);
                } else {
                    a.env = Some(v);
                }
            }
            "seed" => {
                experiment_key_seen = true;
                match v.parse() {
                    Ok(value) => a.seed = Some(value),
                    Err(_) => record_query_error(
                        &mut a.error,
                        AutostartError::InvalidValue {
                            key: k.clone(),
                            value: v,
                        },
                    ),
                }
            }
            "iters" => {
                experiment_key_seen = true;
                match v.parse() {
                    Ok(value) => a.iterations = Some(value),
                    Err(_) => record_query_error(
                        &mut a.error,
                        AutostartError::InvalidValue {
                            key: k.clone(),
                            value: v,
                        },
                    ),
                }
            }
            "envs" => {
                experiment_key_seen = true;
                match v.parse() {
                    Ok(value) => a.num_envs = Some(value),
                    Err(_) => record_query_error(
                        &mut a.error,
                        AutostartError::InvalidValue {
                            key: k.clone(),
                            value: v,
                        },
                    ),
                }
            }
            "lanes" => {
                experiment_key_seen = true;
                match v.parse() {
                    Ok(value) => a.shown_lanes = Some(value),
                    Err(_) => record_query_error(
                        &mut a.error,
                        AutostartError::InvalidValue {
                            key: k.clone(),
                            value: v,
                        },
                    ),
                }
            }
            "go" => match v.as_str() {
                "1" | "true" => go = true,
                "0" | "false" => go = false,
                _ => record_query_error(
                    &mut a.error,
                    AutostartError::InvalidValue {
                        key: k.clone(),
                        value: v,
                    },
                ),
            },
            "measure" => {
                experiment_key_seen = true;
                match v.as_str() {
                    "1" | "true" => a.measure = Some(true),
                    "0" | "false" => a.measure = Some(false),
                    _ => record_query_error(
                        &mut a.error,
                        AutostartError::InvalidValue {
                            key: k.clone(),
                            value: v,
                        },
                    ),
                }
            }
            "policy" => {
                experiment_key_seen = true;
                if is_same_origin_policy_url(&v) {
                    a.policy_url = Some(v);
                } else {
                    record_query_error(
                        &mut a.error,
                        AutostartError::InvalidValue {
                            key: k.clone(),
                            value: v,
                        },
                    );
                }
            }
            "watch" => {
                experiment_key_seen = true;
                match v.as_str() {
                    "1" | "true" => a.watch = Some(true),
                    "0" | "false" => a.watch = Some(false),
                    _ => record_query_error(
                        &mut a.error,
                        AutostartError::InvalidValue {
                            key: k.clone(),
                            value: v,
                        },
                    ),
                }
            }
            "smoothness" => {
                experiment_key_seen = true;
                match v.as_str() {
                    "1" | "true" => smoothness = true,
                    "0" | "false" => smoothness = false,
                    _ => record_query_error(
                        &mut a.error,
                        AutostartError::InvalidValue {
                            key: k.clone(),
                            value: v,
                        },
                    ),
                }
            }
            // `known` admitted only the keys matched above; should the two lists ever drift, the
            // key is reported like any other unsupported one instead of aborting the page.
            _ => record_query_error(&mut a.error, AutostartError::UnknownKey { key: k.clone() }),
        }
    }

    let autostart = if a.error.is_some() {
        Some(a)
    } else if experiment_key_seen && !go {
        a.error = Some(AutostartError::RequiresOptIn);
        Some(a)
    } else if go {
        Some(a)
    } else {
        None
    };
    (autostart, smoothness)
}

#[cfg(test)]
mod tests {
    use super::{Autostart, AutostartError, is_same_origin_policy_url, parse_browser_request};

    /// The autostart request a query produces, if any.
    fn autostart(query: &str) -> Option<Autostart> {
        parse_browser_request(query).autostart
    }

    #[test]
    fn malformed_opt_in_values_are_not_dropped() {
        let parsed = autostart("?algo=reinforce&iters=wat&go=1").expect("autostart is present");
        assert!(matches!(
            parsed.error,
            Some(AutostartError::InvalidValue { ref key, .. }) if key == "iters"
        ));
    }

    #[test]
    fn unknown_query_keys_are_explicit() {
        let parsed = autostart("?algo=reinforce&go=1&surprise=1").expect("autostart is present");
        assert!(matches!(
            parsed.error,
            Some(AutostartError::UnknownKey { .. })
        ));
    }

    #[test]
    fn experiment_parameters_require_opt_in() {
        let parsed = autostart("?algo=reinforce").expect("autostart is present");
        assert_eq!(parsed.error, Some(AutostartError::RequiresOptIn));
        let measured = autostart("?measure=1").expect("autostart is present");
        assert_eq!(measured.error, Some(AutostartError::RequiresOptIn));
    }

    /// Each knob has exactly one key name.
    #[test]
    fn long_key_names_are_unknown() {
        for (query, key) in [
            ("?iterations=2&go=1", "iterations"),
            ("?num_envs=2&go=1", "num_envs"),
            ("?shown_lanes=2&go=1", "shown_lanes"),
            ("?autostart=1", "autostart"),
        ] {
            let parsed = autostart(query).expect("autostart is present");
            assert_eq!(
                parsed.error,
                Some(AutostartError::UnknownKey {
                    key: key.to_string()
                }),
                "{query}"
            );
        }
    }

    #[test]
    fn measurement_is_decoded_into_the_opted_in_run() {
        let parsed = autostart("?%6deasure=%31&go=%74rue").expect("encoded opt-in query");
        assert_eq!(parsed.error, None);
        assert_eq!(parsed.measure, Some(true));
    }

    #[test]
    fn smoothness_is_a_distinct_opted_in_request_option() {
        let parsed = parse_browser_request("?measure=1&smoothness=1&go=1");
        let request = parsed.autostart.expect("opt-in query");
        assert_eq!(request.error, None);
        assert_eq!(request.measure, Some(true));
        assert_eq!(parsed.options, Some(super::RunOptions { smoothness: true }));

        let rejected = parse_browser_request("?smoothness=1");
        let request = rejected.autostart.expect("smoothness requires autostart");
        assert_eq!(request.error, Some(AutostartError::RequiresOptIn));
        assert_eq!(rejected.options, None);
    }

    #[test]
    fn malformed_or_duplicate_smoothness_never_admits_opt_in() {
        for query in [
            "?smoothness=maybe&go=1",
            "?smoothness=1&smoothness=0&go=1",
            "?smoothness=%GG&go=1",
        ] {
            let request = parse_browser_request(query)
                .autostart
                .expect("bad option remains visible");
            assert!(request.error.is_some(), "request was admitted: {query}");
            assert_eq!(parse_browser_request(query).options, None);
        }
    }

    #[test]
    fn policy_watch_query_requires_safe_same_origin_path_and_opt_in() {
        for url in [
            "https://evil.example/policy.json",
            "//evil.example/policy.json",
            "/policies/../private.json",
            "/policies/%252e%252e/private.json",
            "/policies\\evil.json",
        ] {
            let query = format!("?policy={url}&go=1");
            assert!(
                parse_browser_request(&query)
                    .autostart
                    .expect("autostart is present")
                    .error
                    .is_some()
            );
        }
        let parsed = parse_browser_request("?policy=%2Fpolicies%2Fppo.policy.json&watch=1&go=1");
        let request = parsed.autostart.expect("autostart is present");
        assert_eq!(request.error, None);
        assert_eq!(
            request.policy_url.as_deref(),
            Some("/policies/ppo.policy.json")
        );
        assert_eq!(request.watch, Some(true));
        assert_eq!(parsed.options, Some(super::RunOptions::default()));

        let malformed = parse_browser_request("?policy=/policies/a.json&watch=yes&go=1");
        assert!(
            malformed
                .autostart
                .expect("autostart is present")
                .error
                .is_some()
        );
        assert_eq!(
            parse_browser_request("?policy=/policies/a.json")
                .autostart
                .expect("autostart is present")
                .error,
            Some(AutostartError::RequiresOptIn)
        );
    }

    /// the query value is decoded once, so a percent-encoded sequence that survives it was
    /// encoded twice and is refused, as is a `.`/`..` segment or backslash the one decode reveals.
    #[test]
    fn policy_urls_refuse_double_encoding_and_decoded_traversal() {
        for raw in [
            "/policies/%252e%252e/private.json",
            "/policies/%252E%252E/private.json",
            "/policies/%252e/a.json",
            "/policies%252f..%252fprivate.json",
            "/policies%252Fprivate.json",
            "/policies%255cprivate.json",
            "/policies%255Cprivate.json",
            "/policies/ppo%2541.policy.json",
            "/policies/ppo.policy.json%253fv=1",
            "/policies/%2e%2e/private.json",
            "/policies/.%2e/private.json",
            "/policies/%2E/a.json",
            "%2fpolicies%2f..%2fprivate.json",
            "/policies%5cprivate.json",
            "/policies/./a.json",
            "/policies/a.json?..",
        ] {
            let query = format!("?policy={raw}&watch=1&go=1");
            let parsed = parse_browser_request(&query);
            let request = parsed.autostart.expect("rejected policy stays visible");
            assert!(
                matches!(request.error, Some(AutostartError::InvalidValue { ref key, .. }) if key == "policy"),
                "policy was admitted: {raw}"
            );
            assert_eq!(request.policy_url, None, "{raw}");
            assert_eq!(parsed.options, None, "{raw}");
        }
        for decoded in [
            "/policies/%2e%2e/a.json",
            "/a%2F.json",
            "/a%5c.json",
            "/a%41.json",
        ] {
            assert!(!is_same_origin_policy_url(decoded), "{decoded}");
        }
    }

    /// Every shape of URL accepted before that carries no percent-encoding stays accepted,
    /// raw or with its characters encoded once.
    #[test]
    fn plain_policy_urls_stay_accepted() {
        for (raw, url) in [
            ("/policies/ppo.policy.json", "/policies/ppo.policy.json"),
            ("%2Fpolicies%2Fppo.policy.json", "/policies/ppo.policy.json"),
            (
                "/policies/cartpole.policy.json",
                "/policies/cartpole.policy.json",
            ),
            (
                "/%70olicies/sac_v1-2.policy.json",
                "/policies/sac_v1-2.policy.json",
            ),
            ("/policies/v1.2/a..b.json", "/policies/v1.2/a..b.json"),
            ("/~user/.well/a.json", "/~user/.well/a.json"),
            (
                "/policies/ppo.policy.json?v=1",
                "/policies/ppo.policy.json?v=1",
            ),
            ("/policies/100%25.json", "/policies/100%.json"),
        ] {
            assert!(is_same_origin_policy_url(url), "{url}");
            let query = format!("?policy={raw}&watch=1&go=1");
            let request = parse_browser_request(&query)
                .autostart
                .expect("opt-in policy query");
            assert_eq!(request.error, None, "{raw}");
            assert_eq!(request.policy_url.as_deref(), Some(url), "{raw}");
        }
    }

    #[test]
    fn encoded_duplicate_measurement_keys_are_rejected() {
        let parsed = autostart("?measure=1&mea%73ure=0&go=1").expect("invalid query stays visible");
        assert!(matches!(
            parsed.error,
            Some(AutostartError::DuplicateKey { ref key }) if key == "measure"
        ));
    }

    #[test]
    fn malformed_encoding_cannot_produce_an_enabled_measurement_run() {
        for query in [
            "?measure=%&go=1",
            "?measure=%GG&go=1",
            "?mea%FFsure=1&go=1",
            "?measure=trueish&go=1",
        ] {
            let parsed = autostart(query).expect("invalid query stays visible");
            assert!(parsed.error.is_some(), "query was admitted: {query}");
        }
    }

    /// Hostile page URLs: the query parser returns a value for every input (truncated or invalid
    /// percent escapes, invalid UTF-8, overflowing and negative numbers, empty and repeated keys,
    /// separators only, very long input) and never admits options for a rejected request.
    #[test]
    fn hostile_queries_are_reported_never_panicking() {
        let mut queries: Vec<String> = [
            "",
            "?",
            "??",
            "&",
            "&&&",
            "=",
            "==",
            "?=1",
            "?&go=1",
            "?go",
            "?go=",
            "?go==1",
            "?%",
            "?%2",
            "?%zz=1",
            "?%E2%82=1",
            "?go=%FF",
            "?go=1&%C3%28=1",
            "?algo=%00&go=1",
            "?iters=18446744073709551616&go=1",
            "?iters=-1&go=1",
            "?iters=+1&go=1",
            "?iters=1e9&go=1",
            "?seed=99999999999999999999999&go=1",
            "?envs=0x10&go=1",
            "?lanes=-0&go=1",
            "?measure=1",
            "?measure=1&go=0",
            "?measure=&go=1",
            "?measure=1&measure=1&go=1",
            "?smoothness=1",
            "?policy=&go=1",
            "?policy=%2F&go=1",
            "?policy=//evil/p.json&go=1",
            "?watch=2&go=1",
            "?algo=ppo&algo=sac&go=1",
            "?ALGO=ppo&go=1",
            "?algo=ppo&env=cartpole&iters=1&go=1&",
            "?algo=\u{1F600}&env=\u{0}&go=1",
            "?+=+&go=1",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        queries.push(format!("?algo={}&go=1", "a".repeat(100_000)));
        queries.push(format!("?{}", "%".repeat(10_000)));
        queries.push("&go=1".repeat(1_000));
        // Every two-token query over a small alphabet of keys, values and broken escapes.
        let tokens = [
            "go=1",
            "algo=",
            "iters=0",
            "iters=x",
            "envs=1",
            "lanes=65",
            "measure=1",
            "%",
            "%4",
            "=",
            "smoothness=1",
            "policy=/p.json",
            "watch=1",
            "seed=-1",
            "",
        ];
        for first in tokens {
            for second in tokens {
                queries.push(format!("?{first}&{second}"));
                queries.push(format!("{first}{second}"));
            }
        }
        for query in &queries {
            let request = parse_browser_request(query);
            if let Some(error) = request
                .autostart
                .as_ref()
                .and_then(|autostart| autostart.error.as_ref())
            {
                assert!(request.options.is_none(), "{query:?}");
                // The reason renders as text for the page's notice.
                assert!(!error.to_string().is_empty(), "{query:?}");
            }
        }
    }

    #[test]
    fn weights_names_must_be_one_plain_safetensors_file() {
        use super::is_plain_weights_file_name;
        for name in [
            "actor.safetensors",
            "ppo-cartpole.v2.safetensors",
            ".safetensors",
        ] {
            assert!(is_plain_weights_file_name(name), "{name}");
        }
        for name in [
            "",
            ".",
            "..",
            "actor.bin",
            "actor.safetensors.json",
            "../actor.safetensors",
            "dir/actor.safetensors",
            "dir\\actor.safetensors",
            "/actor.safetensors",
            "%2e%2e%2factor.safetensors",
            "actor.safetensors?x=1",
            "actor#.safetensors",
            "actor\n.safetensors",
            "\u{0}.safetensors",
        ] {
            assert!(!is_plain_weights_file_name(name), "{name:?}");
        }
    }
}
