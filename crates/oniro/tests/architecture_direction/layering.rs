// Layering ratchet. Every `crate::` path in `src/` is expanded,
// `use` groups included, from production code only: comments, literals and `cfg(test)` items are
// blanked first. The allowlists below record the upward edges per file; a new edge fails, and
// so does an entry whose count dropped, so the lists only ever shrink.

/// Top-level modules that hold trainers: every algorithm family registered in `registry.rs`'s
/// `Algo` table (each continuous sibling beside its discrete owner), the shared model-based
/// `round_loop`, the realtime SAC trainer, and the GPU-resident `wedge` tier.
const TRAINER_MODULES: &[&str] = &[
    "ppo",
    "ppo_continuous",
    "q_learning",
    "realtime",
    "reinforce",
    "reinforce_continuous",
    "round_loop",
    "sac",
    "sac_continuous",
    "tdmpc2",
    "tdmpc2_continuous",
    "wedge",
    "world_model",
];

/// Top-level modules that implement `Algo` without being a trainer themselves.
const REGISTRY_ADAPTERS: &[&str] = &["wedge_algo"];

/// Toolkit files that still reach up into `crate::run`; none since transition counting moved
/// into `toolkit::transitions`.
const TOOLKIT_RUN_ALLOWED: &[(&str, usize)] = &[];

/// Trainer files that still reach up into `crate::run`; none since the ambient progress seam
/// (iteration, round and resident ticks, live updates, the in-run population and the
/// checkpoint-after-events boundary) moved into `toolkit::progress`. The CPU trainers held 45
/// production uses and the `wedge/` tier 12 `resident_tick` calls before that move.
const TRAINER_RUN_ALLOWED: &[(&str, usize)] = &[];

/// Resident files that still name a Burn network through a CPU trainer module instead of
/// its `toolkit`/`space` owner, counted per imported network; none since the TD-MPC2 aggregates
/// moved into `toolkit::nets` and the PPO aliases into `space` (12 imports in 6 files before).
const RESIDENT_CPU_NET_ALLOWED: &[(&str, usize)] = &[];

/// Blank comments and string/char literals to spaces, keeping newlines, so the scans below see
/// only code.
#[must_use]
fn code_only(source: &str) -> String {
    let chars: Vec<char> = source.chars().collect();
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    let mut out = String::with_capacity(source.len());
    let blank = |out: &mut String, c: char| out.push(if c == '\n' { '\n' } else { ' ' });
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        if c == '/' && next == Some('/') {
            while i < chars.len() && chars[i] != '\n' {
                blank(&mut out, chars[i]);
                i += 1;
            }
        } else if c == '/' && next == Some('*') {
            let mut depth = 0usize;
            while i < chars.len() {
                if chars[i] == '/' && chars.get(i + 1) == Some(&'*') {
                    depth += 1;
                    out.push_str("  ");
                    i += 2;
                } else if chars[i] == '*' && chars.get(i + 1) == Some(&'/') {
                    depth -= 1;
                    out.push_str("  ");
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    blank(&mut out, chars[i]);
                    i += 1;
                }
            }
        } else if c == 'r'
            && matches!(next, Some('"' | '#'))
            && (i == 0
                || !ident(chars[i - 1])
                || (matches!(chars[i - 1], 'b' | 'c') && (i < 2 || !ident(chars[i - 2]))))
            && {
                let hashes = chars[i + 1..].iter().take_while(|&&h| h == '#').count();
                chars.get(i + 1 + hashes) == Some(&'"')
            }
        {
            let hashes = chars[i + 1..].iter().take_while(|&&h| h == '#').count();
            let body = i + 2 + hashes;
            let mut end = body;
            while end < chars.len()
                && !(chars[end] == '"'
                    && chars[end + 1..]
                        .iter()
                        .take(hashes)
                        .filter(|&&h| h == '#')
                        .count()
                        == hashes)
            {
                end += 1;
            }
            let end = (end + 1 + hashes).min(chars.len());
            for &skipped in &chars[i..end] {
                blank(&mut out, skipped);
            }
            i = end;
        } else if c == '"' {
            blank(&mut out, c);
            i += 1;
            while i < chars.len() && chars[i] != '"' {
                let step = if chars[i] == '\\' { 2 } else { 1 };
                let skipped_chars = chars.iter().skip(i).take(step);
                for &skipped in skipped_chars {
                    blank(&mut out, skipped);
                }
                i += step;
            }
            if i < chars.len() {
                blank(&mut out, chars[i]);
                i += 1;
            }
        } else if c == '\'' && (next == Some('\\') || chars.get(i + 2) == Some(&'\'')) {
            // A char literal, not a lifetime; an escape's own quote (`'\''`) is skipped.
            let mut end = if next == Some('\\') { i + 3 } else { i + 2 };
            while end < chars.len() && chars[end] != '\'' {
                end += 1;
            }
            let end = (end + 1).min(chars.len());
            for &skipped in &chars[i..end] {
                blank(&mut out, skipped);
            }
            i = end;
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

/// Remove every item enabled only by `#[cfg(test)]` or `#[cfg(all(test, ..))]` from comment-free code.
#[must_use]
fn without_test_items(code: &str) -> String {
    let mut chars: Vec<char> = code.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let rest: String = chars[i..chars.len().min(i + 20)].iter().collect();
        if !(rest.starts_with("#[cfg(test)]") || rest.starts_with("#[cfg(all(test,")) {
            i += 1;
            continue;
        }
        let mut depth = 0i32;
        let mut end = i;
        while end < chars.len() {
            match chars[end] {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' => depth -= 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                ';' if depth == 0 => break,
                _ => {}
            }
            end += 1;
        }
        let end = (end + 1).min(chars.len());
        for c in &mut chars[i..end] {
            if *c != '\n' {
                *c = ' ';
            }
        }
        i = end;
    }
    chars.into_iter().collect()
}

/// Expand one path or `use` tree that starts at `chars[*pos]`, pushing each leaf path.
fn expand_tree(chars: &[char], pos: &mut usize, prefix: &[String], out: &mut Vec<Vec<String>>) {
    let skip_ws = |pos: &mut usize| {
        while *pos < chars.len() && chars[*pos].is_whitespace() {
            *pos += 1;
        }
    };
    let read_ident = |pos: &mut usize| {
        let start = *pos;
        while *pos < chars.len() && (chars[*pos].is_alphanumeric() || chars[*pos] == '_') {
            *pos += 1;
        }
        chars[start..*pos].iter().collect::<String>()
    };
    skip_ws(pos);
    match chars.get(*pos) {
        Some('{') => {
            *pos += 1;
            loop {
                skip_ws(pos);
                match chars.get(*pos) {
                    None => break,
                    Some('}') => {
                        *pos += 1;
                        break;
                    }
                    _ => {}
                }
                let before = *pos;
                expand_tree(chars, pos, prefix, out);
                skip_ws(pos);
                if chars.get(*pos) == Some(&',') {
                    *pos += 1;
                }
                if *pos == before {
                    *pos += 1;
                }
            }
        }
        Some('*') => {
            *pos += 1;
            out.push([prefix, &["*".to_owned()]].concat());
        }
        _ => {
            let segment = read_ident(pos);
            if segment.is_empty() {
                return;
            }
            let path = [prefix, slice::from_ref(&segment)].concat();
            let after = *pos;
            skip_ws(pos);
            if chars.get(*pos) == Some(&':') && chars.get(*pos + 1) == Some(&':') {
                *pos += 2;
                expand_tree(chars, pos, &path, out);
            } else {
                *pos = after;
                out.push(path);
                skip_ws(pos);
                if read_ident(pos) == "as" {
                    skip_ws(pos);
                    read_ident(pos);
                } else {
                    *pos = after;
                }
            }
        }
    }
}

/// Every `crate::` path in production `code`, relative to the crate root.
#[must_use]
fn crate_paths(source: &str) -> Vec<Vec<String>> {
    let chars: Vec<char> = without_test_items(&code_only(source)).chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 7 <= chars.len() {
        let boundary = i == 0 || !(chars[i - 1].is_alphanumeric() || chars[i - 1] == '_');
        if boundary && chars[i..i + 7].iter().copied().eq("crate::".chars()) {
            let mut pos = i + 7;
            expand_tree(&chars, &mut pos, &[], &mut out);
            i = pos.max(i + 7);
        } else {
            i += 1;
        }
    }
    out
}

/// Every production source under `src/`, keyed by its `/`-separated path relative to `src/`.
/// Out-of-line test modules (`tests.rs`, `*_tests.rs`, and files under a `tests/` directory) are skipped.
#[must_use]
fn production_sources() -> Vec<(String, String)> {
    fn walk(dir: &Path, root: &Path, out: &mut Vec<(String, String)>) {
        let entries = fs::read_dir(dir)
            .unwrap_or_else(|error| panic!("expected to list {}: {error}", dir.display()));
        for entry in entries {
            let path = entry.expect("readable directory entry").path();
            if path.is_dir() {
                if path.file_name().is_some_and(|name| name == "tests") {
                    continue;
                }
                walk(&path, root, out);
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
                continue;
            };
            if path.extension().is_none_or(|ext| ext != "rs")
                || stem == "tests"
                || stem.ends_with("_tests")
            {
                continue;
            }
            let relative = path
                .strip_prefix(root)
                .expect("walked path stays under src/")
                .components()
                .map(|part| part.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            let source = fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("expected to read {}: {error}", path.display()));
            out.push((relative, source));
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut out = Vec::new();
    walk(&root, &root, &mut out);
    out.sort();
    assert!(
        out.iter().any(|(path, _)| path == "lib.rs"),
        "the scan must reach src/lib.rs"
    );
    out
}

/// The top-level module a `src/`-relative file belongs to.
#[must_use]
fn top_module(path: &str) -> &str {
    let first = path.split('/').next().unwrap_or(path);
    first.strip_suffix(".rs").unwrap_or(first)
}

/// Count, per file under `in_modules`, the `crate::` paths `violates` flags, and compare the
/// counts with `allowed` in both directions.
fn assert_ratchet(
    rule: &str,
    in_modules: impl Fn(&str) -> bool,
    violates: impl Fn(&[String]) -> bool,
    allowed: &[(&str, usize)],
) {
    let mut found = BTreeMap::<String, usize>::new();
    for (path, source) in production_sources() {
        if !in_modules(top_module(&path)) {
            continue;
        }
        let count = crate_paths(&source)
            .iter()
            .filter(|segments| violates(segments))
            .count();
        if count > 0 {
            found.insert(path, count);
        }
    }
    let mut problems = Vec::new();
    for (path, &count) in &found {
        match allowed.iter().find(|(entry, _)| entry == path) {
            None => problems.push(format!(
                "new violation: src/{path} has {count}; move the dependency to its downward owner"
            )),
            Some(&(_, limit)) if count > limit => problems.push(format!(
                "new violation: src/{path} has {count}, allowlist permits {limit}; move the new \
                 dependency to its downward owner"
            )),
            Some(_) => {}
        }
    }
    for &(path, limit) in allowed {
        let count = found.get(path).copied().unwrap_or(0);
        if count < limit {
            problems.push(format!(
                "stale allowlist entry: src/{path} now has {count}, allowlist says {limit}; \
                 shrink the entry to {count} (remove it at 0) in tests/architecture_direction/layering.rs"
            ));
        }
    }
    assert!(problems.is_empty(), "{rule}:\n  {}", problems.join("\n  "));
}

#[test]
fn layering_scanner_reads_code_not_comments_or_literals() {
    let source = "use crate::{a, run::{x, y as z}, b::*};\n\
                  // crate::run::comment\n\
                  /* crate::run::block /* nested */ */\n\
                  let s = \"crate::run::string\"; let r = r#\"crate::run::raw\"#;\n\
                  let c = '\"'; fn f<'a>() { crate::run::tick(1); }\n\
                  #[cfg(test)]\nmod tests { use crate::run::hidden; }\n\
                  #[cfg(all(test, unix))]\nfn gated() { crate::run::hidden(); }\n\
                  let q = '\\''; fn g() { crate::run_metadata::x(); }\n";
    let paths: Vec<String> = crate_paths(source)
        .iter()
        .map(|segments| segments.join("::"))
        .collect();
    assert_eq!(
        paths,
        [
            "a",
            "run::x",
            "run::y",
            "b::*",
            "run::tick",
            "run_metadata::x"
        ],
        "only production-code paths count, and `run_metadata` is not `run`"
    );
}

#[test]
fn every_registered_family_is_classified_for_the_layering_ratchet() {
    for (path, source) in production_sources() {
        if code_only(&source).contains("impl Algo for ") {
            let module = top_module(&path);
            assert!(
                TRAINER_MODULES.contains(&module) || REGISTRY_ADAPTERS.contains(&module),
                "src/{path} registers an algorithm; list `{module}` in TRAINER_MODULES (or \
                 REGISTRY_ADAPTERS if it only adapts another tier)"
            );
        }
    }
}

#[test]
fn toolkit_does_not_reach_up_into_run_orchestration() {
    assert_ratchet(
        "toolkit/ must not import crate::run",
        |module| module == "toolkit",
        |segments| segments[0] == "run",
        TOOLKIT_RUN_ALLOWED,
    );
}

#[test]
fn trainers_do_not_gain_upward_run_dependencies() {
    assert_ratchet(
        "trainers must not add crate::run uses",
        |module| TRAINER_MODULES.contains(&module),
        |segments| segments[0] == "run",
        TRAINER_RUN_ALLOWED,
    );
}

#[test]
fn resident_tier_does_not_import_cpu_trainer_nets() {
    let sources = production_sources();
    // A network is a type deriving Burn's `Module`, or an alias over one.
    let mut nets = BTreeSet::<String>::new();
    let mut aliases = Vec::<(String, String)>::new();
    for (_, source) in &sources {
        let code = without_test_items(&code_only(source));
        let words = |text: &str| {
            text.split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .filter(|word| !word.is_empty())
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        for (at, _) in code.match_indices("#[derive(") {
            let attribute = &code[at..];
            let close = attribute.find(")]").unwrap_or(attribute.len());
            if !words(&attribute[..close])
                .iter()
                .any(|word| word == "Module")
            {
                continue;
            }
            let item = words(&attribute[close..]);
            if let Some(name) = item
                .windows(2)
                .find(|pair| pair[0] == "struct" || pair[0] == "enum")
                .map(|pair| pair[1].clone())
            {
                nets.insert(name);
            }
        }
        for statement in code.split(';') {
            // The alias is the last `type` keyword before the `;`; its right side follows `=`.
            let Some(keyword) = statement.rmatch_indices("type").find(|&(at, _)| {
                let bounded =
                    |c: Option<char>| c.is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
                bounded(statement[..at].chars().next_back())
                    && bounded(statement[at + 4..].chars().next())
            }) else {
                continue;
            };
            let alias = &statement[keyword.0 + 4..];
            if let Some(name) = words(alias).first()
                && let Some((_, rhs)) = alias.split_once('=')
            {
                aliases.push((name.clone(), rhs.to_owned()));
            }
        }
    }
    loop {
        let before = nets.len();
        for (name, rhs) in &aliases {
            if rhs
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .any(|word| nets.contains(word))
            {
                nets.insert(name.clone());
            }
        }
        if nets.len() == before {
            break;
        }
    }
    for known in [
        "ActorCritic",
        "ActorCriticC",
        "GaussianPolicy",
        "TdMpc2Nets",
    ] {
        assert!(
            nets.contains(known),
            "network discovery must find {known}; found {nets:?}"
        );
    }
    assert_ratchet(
        "wedge/ must not import networks through CPU trainer modules",
        |module| module == "wedge",
        |segments| {
            TRAINER_MODULES.contains(&segments[0].as_str())
                && segments[0] != "wedge"
                && segments.last().is_some_and(|leaf| nets.contains(leaf))
        },
        RESIDENT_CPU_NET_ALLOWED,
    );
}

/// What in one production `source`, test items excluded, drives a future some way other than
/// cubecl's executor (tests may drive the browser seam with pollster). The
/// resident tier's blocking adapters are `block_on` over the shared async body, and cubecl's
/// `read_sync` is itself `block_on(read_async)`, so a second executor would be a second
/// scheduler. A `block_on(` call counts only as `cubecl::future::block_on(`, or as
/// `future::block_on(` in a file that imports `use cubecl::future;`. Naming `pollster`, aliasing
/// anything `as future` and defining a local `mod future` are flagged too, since each would let
/// `future::block_on(` resolve elsewhere.
#[must_use]
fn foreign_executor_uses(source: &str) -> Vec<&'static str> {
    let code = without_test_items(&code_only(source));
    let words: Vec<&str> = code
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|word| !word.is_empty())
        .collect();
    let mut found = Vec::new();
    if words.contains(&"pollster") {
        found.push("names pollster");
    }
    if words.windows(2).any(|pair| pair == ["as", "future"]) {
        found.push("aliases something `as future`");
    }
    if words.windows(2).any(|pair| pair == ["mod", "future"]) {
        found.push("defines a local `mod future`");
    }
    let compact: String = code.split_whitespace().collect();
    let imports_cubecl = compact.contains("usecubecl::future;")
        || compact.match_indices("usecubecl::{").any(|(at, prefix)| {
            compact[at + prefix.len()..]
                .split('}')
                .next()
                .is_some_and(|group| group.split(',').any(|item| item == "future"))
        });
    let foreign_call = compact.match_indices("block_on(").any(|(at, _)| {
        let before = &compact[..at];
        let through_import =
            imports_cubecl && before.ends_with("future::") && !before.ends_with("::future::");
        !(before.ends_with("cubecl::future::") || through_import)
    });
    if foreign_call {
        found.push("calls a `block_on(` that is not cubecl's");
    }
    found
}

#[test]
fn executor_scanner_flags_every_route_around_cubecl() {
    let cubecl = "use cubecl::future;\nfn f() { future::block_on(body()); }\n\
                  fn g() { cubecl::future::block_on(body()); }\n\
                  use cubecl::{CubeElement, future};\nfn h() { future::block_on(body()); }\n\
                  // pollster::block_on(x) in a comment\nlet s = \"as future\";\n\
                  #[cfg(test)]\nmod tests { fn t() { pollster::block_on(browser()); } }\n";
    assert!(
        foreign_executor_uses(cubecl).is_empty(),
        "cubecl's executor, comments, literals and test items pass: {:?}",
        foreign_executor_uses(cubecl)
    );
    for (source, finding) in [
        ("fn f() { pollster::block_on(body()); }", "names pollster"),
        (
            "use cubecl::future;\nfn f() { use pollster as future; future::block_on(b()); }",
            "names pollster",
        ),
        (
            "use cubecl::future;\nfn f() { use other::executor as future; future::block_on(b()); }",
            "aliases something `as future`",
        ),
        (
            "use cubecl::future;\nmod future { pub fn block_on() {} }",
            "defines a local `mod future`",
        ),
        (
            "fn f() { future::block_on(body()); }",
            "calls a `block_on(` that is not cubecl's",
        ),
        (
            "use cubecl::future;\nfn f() { other::future::block_on(b()); }",
            "calls a `block_on(` that is not cubecl's",
        ),
        (
            "use cubecl::future;\nuse other::block_on;\nfn f() { block_on(b()); }",
            "calls a `block_on(` that is not cubecl's",
        ),
    ] {
        assert!(
            foreign_executor_uses(source).contains(&finding),
            "{source:?} must be flagged with {finding:?}, got {:?}",
            foreign_executor_uses(source)
        );
    }
}

#[test]
fn resident_tier_blocks_only_on_cubecl_executor() {
    let wedge: Vec<(String, String)> = production_sources()
        .into_iter()
        .filter(|(path, _)| path.starts_with("wedge/"))
        .collect();
    let adapters = wedge
        .iter()
        .filter(|(_, source)| without_test_items(&code_only(source)).contains("future::block_on("))
        .count();
    assert!(
        adapters >= 5,
        "the scan must reach the resident blocking adapters, found {adapters} files"
    );
    let offenders: Vec<String> = wedge
        .iter()
        .flat_map(|(path, source)| {
            foreign_executor_uses(source)
                .into_iter()
                .map(move |finding| format!("{path}: {finding}"))
        })
        .collect();
    assert!(
        offenders.is_empty(),
        "resident code must block only on cubecl's executor: {offenders:#?}"
    );
}
