// SPDX-License-Identifier: AGPL-3.0-only
//! A sandboxed Jinja2 for chat templates, rendering as transformers' environment does:
//! ImmutableSandboxedEnvironment with trim_blocks, lstrip_blocks and loop controls, `tojson` as
//! json.dumps(ensure_ascii=False), and the globals `raise_exception`, `dict`, `namespace` (no
//! underscore names) and `strftime_now`.
//!
//! Values follow Python: truthiness, 1 == 1.0 == True, str() and repr() of numbers, lists and
//! dicts, str/list/dict methods (the ones that change a list or dict are refused). A template
//! error is an `Err`, never a panic; output size, loop work and macro recursion are capped.

mod eval;
mod filters;
mod lexer;
mod methods;
mod ops;
mod parser;
mod strftime;
mod tests;
mod value;

pub use eval::MAX_OUTPUT;
pub(crate) use lexer::py_space;
pub use value::{List, Map, Object, Value};

use crate::Result;

/// The wall-clock time `strftime_now` formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clock {
    pub year: i32,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
}

impl Clock {
    /// The time `secs` seconds after 1970-01-01 00:00:00 UTC, in UTC.
    pub fn from_unix_utc(secs: i64) -> Clock {
        let days = secs.div_euclid(86400);
        let rem = secs.rem_euclid(86400);
        let (y, m, d) = strftime::civil_from_days(days);
        Clock {
            year: y as i32,
            month: m,
            day: d,
            hour: (rem / 3600) as u32,
            minute: (rem / 60 % 60) as u32,
            second: (rem % 60) as u32,
        }
    }

    /// The current UTC time.
    pub fn now_utc() -> Clock {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        Clock::from_unix_utc(secs)
    }

    /// The current local time, as Python's datetime.now(). Unix uses localtime_r; elsewhere
    /// (Windows) this is UTC.
    pub fn now_local() -> Clock {
        #[cfg(unix)]
        {
            // SAFETY: time(NULL) only returns the time; localtime_r writes the zeroed tm we own.
            unsafe {
                let t = libc::time(std::ptr::null_mut());
                let mut tm: libc::tm = std::mem::zeroed();
                if !libc::localtime_r(&t, &mut tm).is_null() {
                    return Clock {
                        year: tm.tm_year + 1900,
                        month: (tm.tm_mon + 1) as u32,
                        day: tm.tm_mday as u32,
                        hour: tm.tm_hour as u32,
                        minute: tm.tm_min as u32,
                        second: tm.tm_sec.min(59) as u32,
                    };
                }
            }
        }
        Clock::now_utc()
    }
}

/// A parsed template.
#[derive(Debug)]
pub struct Template {
    body: Vec<parser::Stmt>,
}

impl Template {
    /// Parses `source` once; syntax errors are reported here.
    pub fn new(source: &str) -> Result<Template> {
        on_big_stack(|| {
            let tokens = lexer::tokenize(source)?;
            Ok(Template {
                body: parser::parse(tokens)?,
            })
        })
    }

    /// Renders with the variables in `ctx`; `now` is what strftime_now formats.
    pub fn render(&self, ctx: &Map, now: Clock) -> Result<String> {
        on_big_stack(|| eval::render(&self.body, ctx, now))
    }
}

/// Stack for parsing and rendering; the nesting limits are sized to fit it.
const STACK: usize = 64 << 20;

/// Runs `f` on a scoped thread with a known stack, so nesting limits hold
/// whatever thread the caller is on.
fn on_big_stack<T: Send>(f: impl FnOnce() -> Result<T> + Send) -> Result<T> {
    std::thread::scope(|s| {
        let h = std::thread::Builder::new()
            .name("jinja".into())
            .stack_size(STACK)
            .spawn_scoped(s, f)
            .map_err(|e| crate::Error(format!("cannot start the template thread: {}", e)))?;
        h.join()
            .unwrap_or_else(|_| Err(crate::Error("the template engine panicked".into())))
    })
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn now() -> Clock {
        Clock::from_unix_utc(1_772_719_629)
    }

    fn run(src: &str) -> Result<String> {
        Template::new(src)?.render(&Map::new(), now())
    }

    fn fails(src: &str) {
        assert!(run(src).is_err(), "expected an error from {:?}", src);
    }

    #[test]
    fn basics() {
        assert_eq!(run("{{ 1 + 2 }}|{{ 'a' ~ 3 }}").unwrap(), "3|a3");
        assert_eq!(run("{{ [1,2,3][::9223372036854775807] }}").unwrap(), "[1]");
        assert_eq!(run("{{ [1,2,3][::-9223372036854775807] }}").unwrap(), "[3]");
        assert_eq!(
            run("{{ [1,2,3][-9223372036854775807:9223372036854775807] }}").unwrap(),
            "[1, 2, 3]"
        );
        assert_eq!(
            run("{{ 'abc'|truncate(5, leeway=9223372036854775807) }}").unwrap(),
            "abc"
        );
        assert_eq!(run("{{ 1234|round(-2) }}").unwrap(), "1200");
        assert_eq!(run("{{ 1250|round(-2) }}").unwrap(), "1200");
    }

    #[test]
    fn errors_are_errors() {
        fails("{{ raise_exception('boom') }}");
        fails("{{ undefined_name.attr }}");
        fails("{{ 9223372036854775807 + 1 }}");
        fails("{{ 5|round(-9223372036854775807) }}");
        fails("{{ 9223372036854775807|round(-1) }}");
        fails("{{ [1]|batch(9223372036854775807, 0)|list }}");
        fails("{{ [1]|slice(9223372036854775807)|list }}");
        fails("{{ {}.update({}) }}");
        fails("{% set ns = namespace() %}{% set ns._x = 1 %}");
        fails("{% for x in 1 %}{% endfor %}");
        fails("{{ strftime_now('%Z') }}");
    }

    #[test]
    fn output_is_capped() {
        fails("{{ 'x' * 100000000 }}");
        fails("{% set ns = namespace(s='ab') %}{% for i in range(40) %}{% set ns.s = ns.s ~ ns.s %}{% endfor %}");
        fails("{% set ns = namespace(s='ab') %}{% for i in range(40) %}{% set ns.s = ns.s + ns.s %}{% endfor %}");
        fails("{% set ns = namespace(l=[1]) %}{% for i in range(40) %}{% set ns.l = ns.l + ns.l %}{% endfor %}");
        fails("{% set ns = namespace(l=[1]) %}{% for i in range(40) %}{% set ns.l = ns.l * 2 %}{% endfor %}");
        fails("{{ ('a\\n' * 1000000)|indent(1000) }}");
        fails("{{ ('ab' * 1000)|replace('', 'x' * 100000) }}");
        fails("{{ (['x' * 10000000] * 100)|tojson }}");
        fails("{{ (['x' * 10000000] * 100)|string }}");
        fails("{{ ('x' * 10000000)|center(100000000) ~ ('x' * 60000000) }}");
        fails("{% for i in range(100) %}{{ 'x' * 1000000 }}{% endfor %}");
    }

    #[test]
    fn runaway_templates_stop() {
        fails("{% macro f(n) %}{{ f(n + 1) }}{% endmacro %}{{ f(0) }}");
        fails("{% for i in range(100000) %}{% for j in range(100000) %}{% endfor %}{% endfor %}");
        fails("{% for x in [1] recursive %}{{ loop([1]) }}{% endfor %}");
        fails(&format!(
            "{{{{ {}1{} }}}}",
            "(".repeat(5000),
            ")".repeat(5000)
        ));
        fails(&format!(
            "{{{{ {}1{} }}}}",
            "[".repeat(5000),
            "]".repeat(5000)
        ));
        fails(&"{% if 1 %}".repeat(5000));
        fails(&format!("{{{{ {} }}}}", vec!["x"; 5000].join("|")));
        fails(&format!("{{{{ 1{} }}}}", " + 1".repeat(100000)));
        fails(&format!("{{{{ {}1 }}}}", "not ".repeat(100000)));
        fails(&format!("{{{{ {}1 }}}}", "-".repeat(100000)));
        let deep = format!("{}{}", "[".repeat(100000), "]".repeat(100000));
        assert!(Value::parse_json(&deep).is_err());
    }

    #[test]
    fn deep_but_legal_nesting_renders() {
        let src = format!("{{{{ {}1{} }}}}", "(".repeat(60), ")".repeat(60));
        assert_eq!(run(&src).unwrap(), "1");
        let src = "{% macro f(n) %}{% if n < 40 %}{{ f(n + 1) }}{% else %}{{ n }}{% endif %}{% endmacro %}{{ f(0) }}";
        assert_eq!(run(src).unwrap(), "40");
    }

    #[test]
    fn namespace_cycles_print_like_python() {
        let src = "{% set ns = namespace() %}{% set ns.me = ns %}{% set ns.l = [ns] %}{{ ns }}|{{ ns.me is sameas ns }}";
        assert_eq!(
            run(src).unwrap(),
            "<Namespace {'me': <Namespace {...}>, 'l': [<Namespace {...}>]}>|True"
        );
        fails("{% set ns = namespace() %}{% set ns.me = ns %}{{ ns|tojson }}");
        fails("{% set ns = namespace(l=[]) %}{% for i in range(1000) %}{% set ns.l = [ns.l] %}{% endfor %}");
        fails("{% for i in range(100000) %}{% set n = namespace() %}{% set m = namespace() %}{% endfor %}");
    }

    #[test]
    fn long_chains_render() {
        let src = format!("{{{{ 1{} }}}}", " + 1".repeat(500));
        assert_eq!(run(&src).unwrap(), "501");
        let src = format!("{{{{ 'a'{} }}}}", "|upper|lower".repeat(250));
        assert_eq!(run(&src).unwrap(), "a");
        let src = format!("{}x{}", "{% if 1 %}".repeat(90), "{% endif %}".repeat(90));
        assert_eq!(run(&src).unwrap(), "x");
    }

    const EDGE: &[&str] = &[
        "0",
        "-1",
        "1",
        "9223372036854775807",
        "-9223372036854775807 - 1",
        "1e308",
        "-1e308",
        "0.5",
        "-0.0",
        "'nan'|float",
        "'inf'|float",
        "''",
        "'a b\\tc'",
        "'Ünï'",
        "none",
        "true",
        "[]",
        "[1, 'a', none]",
        "[[1, 2], [3]]",
        "{}",
        "{'a': 1, 2: 'b'}",
        "(1,)",
        "x",
        "range(3)",
        "namespace(a=1)",
        "[1, 2]|map('string')",
    ];

    const FILTERS: &[&str] = &[
        "abs",
        "attr",
        "batch",
        "capitalize",
        "center",
        "count",
        "length",
        "d",
        "default",
        "dictsort",
        "e",
        "escape",
        "forceescape",
        "filesizeformat",
        "first",
        "float",
        "format",
        "groupby",
        "indent",
        "int",
        "items",
        "join",
        "last",
        "list",
        "lower",
        "upper",
        "title",
        "map",
        "max",
        "min",
        "pprint",
        "select",
        "reject",
        "selectattr",
        "rejectattr",
        "replace",
        "reverse",
        "round",
        "safe",
        "slice",
        "sort",
        "string",
        "striptags",
        "sum",
        "tojson",
        "trim",
        "truncate",
        "unique",
        "urlencode",
        "wordcount",
    ];

    const METHODS: &[&str] = &[
        "get",
        "items",
        "keys",
        "values",
        "copy",
        "format",
        "format_map",
        "strip",
        "split",
        "rsplit",
        "splitlines",
        "startswith",
        "endswith",
        "replace",
        "find",
        "rfind",
        "index",
        "rindex",
        "count",
        "join",
        "upper",
        "title",
        "center",
        "ljust",
        "rjust",
        "zfill",
        "partition",
        "removeprefix",
        "expandtabs",
        "isdigit",
        "append",
        "pop",
        "update",
    ];

    /// Every filter, method and operator over edge values: errors are fine, panics are not.
    #[test]
    fn edge_values_never_panic() {
        let ok = |src: &str| {
            if let Err(e) = run(src) {
                assert!(!e.0.contains("panicked"), "{:?} on {:?}", e, src);
            }
        };
        let args = [
            "",
            "()",
            "(1)",
            "(-1)",
            "(0)",
            "(9223372036854775807)",
            "('a')",
            "(none, 2)",
        ];
        let ops = [
            "+",
            "-",
            "*",
            "/",
            "//",
            "%",
            "**",
            "~",
            "==",
            "<",
            "in",
            "and",
            "or",
            "is divisibleby",
        ];
        for a in EDGE {
            for f in FILTERS {
                for x in args {
                    ok(&format!("{{{{ ({})|{}{} }}}}", a, f, x));
                }
            }
            for m in METHODS {
                for x in args {
                    let x = if x.is_empty() { "()" } else { x };
                    ok(&format!("{{{{ ({}).{}{} }}}}", a, m, x));
                }
            }
            for b in EDGE {
                for op in ops {
                    ok(&format!("{{{{ ({}) {} ({}) }}}}", a, op, b));
                }
                ok(&format!("{{{{ ({})[{}] }}}}", a, b));
                ok(&format!("{{{{ ({})[{}:{}:{}] }}}}", a, b, b, b));
                ok(&format!(
                    "{{{{ '%s %d %x %.3f'|format({}, {}, {}, {}) }}}}",
                    a, b, b, b
                ));
                ok(&format!(
                    "{{{{ '{{:>10}}{{:.2f}}{{!r}}'.format({}, {}, {}) }}}}",
                    a, b, a
                ));
            }
            ok(&format!(
                "{{% for k in {} %}}{{{{ loop.cycle(1, 2) }}}}{{% endfor %}}",
                a
            ));
            ok(&format!(
                "{{{{ -({}) }}}}{{{{ not ({}) }}}}{{{{ ({}) is number }}}}",
                a, a, a
            ));
        }
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n.max(1) as u64) as usize
        }
    }

    const PIECES: &[&str] = &[
        "{{",
        "}}",
        "{%",
        "%}",
        "{#",
        "#}",
        "(",
        ")",
        "[",
        "]",
        "{",
        "}",
        "|",
        ".",
        ",",
        "'",
        "\"",
        "-",
        "~",
        "*",
        "**",
        "/",
        "//",
        "%",
        " if ",
        " else ",
        " for ",
        " in ",
        " not ",
        "endfor",
        "endif",
        "endmacro",
        "loop",
        "ns",
        "messages",
        "9223372036854775807",
        "-9223372036854775808",
        "1e308",
        "None",
        "true",
        "\\",
        "\n",
        "{% set x = x + x %}",
        "|tojson",
        "|join",
        "|map",
        "|selectattr",
        "|indent(99999)",
        "|batch(2)",
        "[::-1]",
        "{% raw %}",
        "{% endraw %}",
        "{% break %}",
        "{% continue %}",
        "caller()",
        "range(99999)",
    ];

    /// Renders mutated fixture templates; any outcome but a panic is fine.
    #[test]
    fn mutated_templates_never_panic() {
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/chattemplate/templates");
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        files.sort();
        let messages = Value::parse_json(
            r#"[{"role":"system","content":"sys"},{"role":"user","content":"hi"},
                {"role":"assistant","content":"ok","tool_calls":[{"type":"function",
                "function":{"name":"f","arguments":{"a":1}}}]},
                {"role":"tool","content":"r"},{"role":"user","content":[{"type":"text","text":"x"}]}]"#,
        )
        .unwrap();
        let mut ctx = Map::new();
        ctx.insert("messages", messages);
        ctx.insert("add_generation_prompt", Value::Bool(true));
        ctx.insert("bos_token", Value::from("<s>"));
        ctx.insert("eos_token", Value::from("</s>"));
        // BRAHMA_FUZZ_ROUNDS raises the mutations per template for a longer local run
        let rounds: usize = std::env::var("BRAHMA_FUZZ_ROUNDS")
            .ok()
            .and_then(|r| r.parse().ok())
            .unwrap_or(12);
        let seed = std::env::var("BRAHMA_FUZZ_SEED")
            .ok()
            .and_then(|r| r.parse().ok())
            .unwrap_or(0x9e37_79b9_7f4a_7c15u64);
        let mut rng = Rng(seed | 1);
        let mut renders = 0;
        for f in &files {
            let src = std::fs::read_to_string(f).unwrap();
            let chars: Vec<char> = src.chars().collect();
            for _ in 0..rounds {
                let mut m = chars.clone();
                for _ in 0..1 + rng.below(3) {
                    let at = rng.below(m.len() + 1);
                    match rng.below(3) {
                        0 => {
                            let end = (at + 1 + rng.below(20)).min(m.len());
                            m.drain(at.min(end)..end);
                        }
                        1 => {
                            let p = PIECES[rng.below(PIECES.len())];
                            m.splice(at..at, p.chars());
                        }
                        _ => {
                            let end = (at + 1 + rng.below(40)).min(m.len());
                            let copy: Vec<char> = m[at.min(end)..end].to_vec();
                            m.splice(at..at, copy);
                        }
                    }
                }
                let text: String = m.into_iter().collect();
                let r = Template::new(&text).and_then(|t| {
                    renders += 1;
                    t.render(&ctx, now())
                });
                if let Err(e) = r {
                    assert!(!e.0.contains("panicked"), "{:?} on {:?}", e, text);
                }
            }
        }
        assert!(renders > 0);
    }
}
