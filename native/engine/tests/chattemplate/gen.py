# SPDX-License-Identifier: AGPL-3.0-only
"""Expected chat template renders from the Python reference, for native/engine/tests/chattemplate.rs.

Renders each template over a battery of conversations with transformers' jinja2 environment and
its apply_chat_template continue_final_message logic (as the node's Python tokenizer loader had
them before the Rust engine), and prints JSON:
{"cases": [...], "results": [{"name", "source", "tokens", "out": [...]}]}. An `out` entry is
{"ok": text} or {"err": message, "kind": exception class}.

    python gen.py [--fixture] PATH...

A PATH is a .jinja file, a model folder (chat_template.jinja or tokenizer_config.json) or a folder
of either. --fixture writes the committed fixture files (expected/) instead of printing.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from datetime import datetime

import jinja2
import jinja2.ext
from jinja2 import nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = os.path.dirname(os.path.abspath(__file__))

NOW = datetime(2026, 3, 5, 14, 7, 9)
DEFAULT_TOKENS = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>"}
TAG = "CONTINUE_FINAL_MESSAGE_TAG "
NAMED = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")


class Generation(jinja2.ext.Extension):
    """transformers' {% generation %} tag, rendered as its body (no assistant mask here)."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def env():
    """transformers' sandbox for chat templates (a chat template is untrusted code)."""
    if tuple(int(x) for x in jinja2.__version__.split(".")[:3]) < (3, 1, 6):
        raise ImportError("chat templates need jinja2>=3.1.6 (older versions have sandbox escapes)")

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    class TemplateDict:                         # the real `dict` would expose its class to the template
        def __call__(self, *args, **kwargs):
            return dict(*args, **kwargs)

        def fromkeys(self, *args, **kwargs):
            return dict.fromkeys(*args, **kwargs)

    class TemplateNamespace(jinja2.utils.Namespace):
        def __init__(*args, **kwargs):
            self, args = args[0], args[1:]
            attrs = dict(*args, **kwargs)
            for name in attrs:
                TemplateNamespace._check_name(name)
            jinja2.utils.Namespace.__init__(self, attrs)

        def __setitem__(self, name, value):
            TemplateNamespace._check_name(name)
            jinja2.utils.Namespace.__setitem__(self, name, value)

        @staticmethod
        def _check_name(name):
            if isinstance(name, str) and name.startswith("_"):
                raise jinja2.exceptions.SecurityError("chat templates cannot store underscore attributes")

    e = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                      extensions=[jinja2.ext.loopcontrols, Generation])
    e.filters["tojson"] = tojson
    e.globals.update(raise_exception=raise_exception, dict=TemplateDict(), namespace=TemplateNamespace,
                     strftime_now=lambda fmt: NOW.strftime(fmt))
    return e


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather in a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name, e.g. \"Zürich\""},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["city"]}}}
SEARCH = {"type": "function", "function": {
    "name": "search", "description": "Search the web.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}, "limit": {"type": "integer", "default": 5},
        "score": {"type": "number", "minimum": 0.5},
        "tags": {"type": "array", "items": {"type": "string"}},
        "safe": {"type": "boolean"}}, "required": ["query"]}}}
TOOLS = [WEATHER, SEARCH]
DOCS = [{"title": "Lake facts", "text": "Lake Zürich is 40 km long."},
        {"title": "Weather", "text": "It rains 130 days a year.\nMostly in May."}]
SYS = {"role": "system", "content": "You are a helpful assistant."}
CALL_DICT = {"id": "call_1", "type": "function",
             "function": {"name": "get_weather", "arguments": {"city": "Zürich", "unit": "celsius"}}}
CALL_STR = {"id": "call_1", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\": \"Zürich\", \"unit\": \"celsius\"}"}}
CALL2 = {"id": "call_2", "type": "function",
         "function": {"name": "search", "arguments": {"query": "rain \"days\"", "limit": 3, "score": 0.75,
                                                       "tags": ["a", "b"], "safe": True}}}


def case(name, messages, agp=True, cont=False, tools=None, documents=None, **kw):
    return {"name": name, "messages": messages, "add_generation_prompt": agp,
            "continue_final_message": cont, "tools": tools, "documents": documents, "vars": kw}


CASES = [
    case("user", [{"role": "user", "content": "Hello!"}]),
    case("user_noprompt", [{"role": "user", "content": "Hello!"}], agp=False),
    case("system_user", [SYS, {"role": "user", "content": "What is 2+2?"}]),
    case("multi_turn", [SYS, {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! How can I help?"},
                        {"role": "user", "content": "Tell me a joke."}]),
    case("multi_turn_noprompt", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}], agp=False),
    case("parts", [{"role": "user", "content": [{"type": "text", "text": "Describe"}, {"type": "image"},
                                                {"type": "text", "text": " this picture."}]}]),
    case("parts_assistant", [{"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
                             {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                             {"role": "assistant", "content": [{"type": "text", "text": "Hello."}]},
                             {"role": "user", "content": [{"type": "text", "text": "Bye"}]}]),
    case("tools", [SYS, {"role": "user", "content": "Weather in Zürich?"}], tools=TOOLS),
    case("tools_nosystem", [{"role": "user", "content": "Weather in Zürich?"}], tools=TOOLS),
    case("tool_call_dict", [{"role": "user", "content": "Weather in Zürich?"},
                            {"role": "assistant", "content": "", "tool_calls": [CALL_DICT]},
                            {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "{\"temp\": 21}"},
                            {"role": "assistant", "content": "It is 21 °C."},
                            {"role": "user", "content": "Thanks"}], tools=TOOLS),
    case("tool_call_str", [{"role": "user", "content": "Weather in Zürich?"},
                           {"role": "assistant", "content": None, "tool_calls": [CALL_STR]},
                           {"role": "tool", "tool_call_id": "call_1", "content": "21 degrees"}], tools=TOOLS),
    case("tool_calls_parallel", [SYS, {"role": "user", "content": "Weather and rain?"},
                                 {"role": "assistant", "content": "Let me check.", "tool_calls": [CALL_DICT, CALL2]},
                                 {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "sunny"},
                                 {"role": "tool", "tool_call_id": "call_2", "name": "search", "content": "130 days"}],
         tools=TOOLS),
    case("reasoning", [{"role": "user", "content": "2+2?"},
                       {"role": "assistant", "content": "4", "reasoning_content": "Two plus two is four."},
                       {"role": "user", "content": "3+3?"}], enable_thinking=True),
    case("reasoning_last", [{"role": "user", "content": "2+2?"},
                            {"role": "assistant", "content": "4", "reasoning_content": "Simple sum."}], agp=False),
    case("thinking_off", [{"role": "user", "content": "Hi"}], enable_thinking=False),
    case("thinking_on", [SYS, {"role": "user", "content": "Hi"}], enable_thinking=True),
    case("continue", [{"role": "user", "content": "Write a haiku."},
                      {"role": "assistant", "content": "Autumn moonlight—"}], agp=False, cont=True),
    case("continue_parts", [{"role": "user", "content": "Count"},
                            {"role": "assistant", "content": [{"type": "text", "text": "One, two,"}]}], agp=False, cont=True),
    case("documents", [{"role": "user", "content": "How long is the lake?"}], documents=DOCS),
    case("unicode", [{"role": "system", "content": "Réponds en français. 日本語も OK. \"quotes\" and 'apostrophes' \\ back\\slash"},
                     {"role": "user", "content": "  Tabs\tand\nnewlines\r\n and emoji 🎉 and <tags> & </s>  "}]),
    case("empty_content", [{"role": "user", "content": ""}]),
    case("bad_role", [{"role": "narrator", "content": "Once upon a time"}]),
]


def read_template(path):
    """(template, tokens) of a model folder, or a bare .jinja file."""
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return f.read(), dict(DEFAULT_TOKENS)
    cfg = {}
    try:
        with open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
    except FileNotFoundError:
        pass
    tokens = {k: _content(cfg[k]) for k in NAMED if cfg.get(k) is not None}
    try:
        with open(os.path.join(path, "chat_template.jinja"), encoding="utf-8") as f:
            return f.read(), tokens
    except FileNotFoundError:
        t = cfg.get("chat_template")
    if isinstance(t, list):                     # named templates: the default one
        t = next((x["template"] for x in t if x.get("name") == "default"), None)
    return t, tokens


def _content(token):
    return token.get("content") if isinstance(token, dict) else token


def apply(compiled, tokens, c):
    """transformers' apply_chat_template(tokenize=False)."""
    tag = TAG
    chat, final = copy.deepcopy(c["messages"]), None
    if c["continue_final_message"]:
        final = chat[-1].get("content")
        if isinstance(final, (list, tuple)):
            block = next((b for b in reversed(final) if "text" in b), None)
            if block is None:
                raise ValueError("the final message has no text to continue")
            final, block["text"] = block["text"], block["text"] + tag
        elif final is None:
            raise ValueError("the final message has no content to continue")
        else:
            chat[-1]["content"] = final + tag
    text = compiled.render(messages=chat, tools=c["tools"], documents=c["documents"],
                           add_generation_prompt=c["add_generation_prompt"], **{**tokens, **c["vars"]})
    if c["continue_final_message"]:
        if final.strip() not in text or tag.strip() not in text:
            raise ValueError("the chat template removed part of the final message")
        at = text.rindex(tag.strip())
        text = text[:at] if text[at:at + len(tag)] == tag else text[:at].rstrip()
    return text


def run(name, source, tokens):
    out = []
    try:
        compiled = env().from_string(source)
    except Exception as e:  # noqa: BLE001
        return [{"err": str(e), "kind": type(e).__name__}] * len(CASES)
    for c in CASES:
        try:
            out.append({"ok": apply(compiled, tokens, c)})
        except Exception as e:  # noqa: BLE001
            out.append({"err": str(e), "kind": type(e).__name__})
    return out


def collect(paths):
    found = []
    for p in paths:
        if os.path.isfile(p):
            found.append(p)
        elif os.path.isfile(os.path.join(p, "chat_template.jinja")) or os.path.isfile(os.path.join(p, "tokenizer_config.json")):
            found.append(p)
        elif os.path.isdir(p):
            for n in sorted(os.listdir(p)):
                q = os.path.join(p, n)
                if n.endswith(".jinja") or (os.path.isdir(q) and n[0] != "."):
                    found.extend(collect([q]))
    return found


SNIPPET_VARS = {
    "s": "Hello, wörld",
    "n": 42,
    "f": 2.5,
    "items": [3, 1, 4, 1, 5],
    "d": {"a": 1, "b": [True, None], "c": {"x": "y"}},
    "u": "naïve 日本 🎉",
    "msgs": [{"role": "user", "content": " Hi there ", "n": 1},
             {"role": "assistant", "content": "Hello!", "n": 0},
             {"role": "user", "content": "Bye", "n": 2}],
    "tree": [{"name": "a", "children": [{"name": "b", "children": []}, {"name": "c", "children": [{"name": "d"}]}]},
             {"name": "e", "children": None}],
}


def snippets():
    """Language snippets (snippets.txt, split on '===' lines) rendered with SNIPPET_VARS."""
    with open(os.path.join(HERE, "snippets.txt"), encoding="utf-8") as f:
        parts = f.read().split("\n===\n")
    out = []
    for src in parts:
        try:
            r = {"ok": env().from_string(src).render(**SNIPPET_VARS)}
        except Exception as e:  # noqa: BLE001
            r = {"err": str(e), "kind": type(e).__name__}
        out.append({"source": src, **r})
    with open(os.path.join(HERE, "snippets.json"), "w", encoding="utf-8") as f:
        json.dump({"now": NOW.isoformat(), "vars": SNIPPET_VARS, "snippets": out}, f, ensure_ascii=False, indent=0)
        f.write("\n")


def main(argv):
    if argv == ["--snippets"]:
        return snippets()
    fixture = "--fixture" in argv
    paths = [a for a in argv if a != "--fixture"]
    results = []
    for p in collect(paths):
        source, tokens = read_template(p)
        if not source:
            continue
        name = os.path.basename(p.rstrip("/"))
        results.append({"name": name, "path": os.path.abspath(p), "tokens": tokens, "out": run(name, source, tokens)})
    doc = {"now": NOW.isoformat(), "cases": CASES, "results": results}
    if fixture:
        for r in results:
            del r["path"]
        # one file per template keeps each fixture diff reviewable
        out = os.path.join(HERE, "expected")
        os.makedirs(out, exist_ok=True)
        files = {"cases.json": {"now": doc["now"], "cases": CASES}}
        files.update({r["name"] + ".json": {"tokens": r["tokens"], "out": r["out"]} for r in results})
        for name, body in files.items():
            with open(os.path.join(out, name), "w", encoding="utf-8") as f:
                json.dump(body, f, ensure_ascii=False, indent=0)
                f.write("\n")
    else:
        json.dump(doc, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1:])
