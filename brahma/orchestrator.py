# SPDX-License-Identifier: AGPL-3.0-only
"""Orchestrator v1: which of a node's models answers a chat, picked from its prompt.

A node that hosts several models (multimodel.py) needs a model for every chat that names none.
The orchestrator picks it on the token node, from the text of the chat and its attachments only,
and it picks while the message is still being written: the chat page posts its draft to
/api/read_ahead, the orchestrator picks a model for it, and that model's engine prefills the
draft's stable part into its own prefix cache (prefix_cache.py; caches are per model, K/V of one
model mean nothing to another) and warms its predicted experts (tokenroutes.py). When the message
is sent, the same rules run on the final text; a pick that still agrees finds its cache warm.

How it picks, in order (every pick is logged with its reason, see `stats`):

  1. a chat that names a model gets it (the orchestrator is not asked)
  2. one model on the node, or --orchestrator off: the primary model
  3. later turns of a conversation keep the model that answered its first turn ("same
     conversation"): another model would re-read the whole conversation, and its replies would
     change voice mid-way
  4. images attached: a vision-capable model, if the node hosts one; else the primary model
     reads them the way it always has (native/media describes them in words)
  5. the prompt's kind, from transparent rules first (a code fence, source-code keywords, a stack
     trace -> code; LaTeX, equations, arithmetic -> math), else a small classifier (multinomial
     naive Bayes over words and character classes, trained on the examples below when the module
     loads; deterministic, well under a millisecond): code, math or chat
  6. for code (or math): a model tagged for it (its name says coder or math, or its
     manifest.json lists the capability), else the largest model; for chat: the primary model

Generate models (image, video, audio: entries of kind "generate" with a "modality" and a "task", as
GET /api/generate lists them) are selectable too, through `route`: a prompt that asks to make a
picture, a clip, music or speech goes to an installed, available entry of that modality and task.
`pick` (the chat path, /api/chat and read-ahead) only ever returns text models: a chat cannot be
answered by an image model, so a caller that can run a generator asks `route`. The router never runs
a generator itself, and never offers one whose registry entry says it is unavailable here (a
GPU-only runtime on a CPU host): every text model keeps its CPU path.

A wrong pick costs speed (a cold cache, a slower model), never correctness: every model computes
its own replies with its own experts, and the pick never changes which nodes may see a prompt.
Privacy is the request's, whichever model answers (privacy.py: the engine routes by it). The
orchestrator keeps no prompt text: its log holds the model, the kind, the reason and the time.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
from collections import Counter, OrderedDict, deque
from dataclasses import asdict, dataclass


log = logging.getLogger("brahma.orchestrator")

KINDS = ("code", "math", "chat")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".heic", ".tif", ".tiff")
STICKY_MAX = 512                  # conversations whose model is remembered
LOG_MAX = 500                     # picks kept for telemetry
CONFIDENT = 0.6                   # classifier probability below this: "chat" (the primary model)


@dataclass
class Pick:
    model: str                    # slug (multimodel.ModelSet), or a generator entry's id
    kind: str                     # code | math | chat | image | same | one | generate
    reason: str                   # human-readable, no prompt text
    confidence: float = 1.0
    ms: float = 0.0
    target: dict | None = None    # a generator entry's kind, op and api (route only); None: a text model

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["target"] is None:
            d.pop("target")
        return d


# -- generate models (image, video, audio) ---------------------------------------------------
# Entries as GET /api/generate lists them: dict(id, kind="generate", modality, task, installed,
# available, why_not, default_for_task, op, api, ...). An entry without "kind" is a text model. (An
# entry whose kind is itself a modality, the image-only registry's shape before "generate", is read
# as that modality.)
GENERATE_KINDS = ("image", "video", "audio")
# what a prompt asks to make -> (modality, task)
_TASKS = {"image": ("image", "image"), "video": ("video", "video"), "music": ("audio", "music"),
          "speech": ("audio", "speech")}
_MAKE = r"\b(draw|paint|sketch|render|illustrate|generate|create|make|design|produce|compose)\b"
_GENERATE_RULES = {
    "image": re.compile(_MAKE + r".{0,40}\b(image|picture|photo|photograph|drawing|painting|illustration|logo|"
                        r"icon|poster|wallpaper|portrait)s?\b|\b(draw|paint|sketch|illustrate)\b", re.I | re.S),
    "video": re.compile(_MAKE + r".{0,40}\b(video|clip|animation|movie|gif)s?\b", re.I | re.S),
    "music": re.compile(_MAKE + r".{0,40}\b(song|music|melody|tune|sound effect|jingle|soundtrack)s?\b", re.I | re.S),
    "speech": re.compile(r"\b(read|say|speak)\b.{0,30}\b(aloud|out loud)\b|\b(narrate|text to speech|voice ?over)\b|"
                         + _MAKE + r".{0,40}\b(audio ?book|narration|voice ?over|recording of)\b", re.I | re.S),
}


def generate_task(text: str) -> str | None:
    """What a prompt asks to make (image, video, music, speech), from its question part; None for
    anything else (questions about images, code, chat)."""
    q = question_of(text)
    for task in ("video", "music", "speech", "image"):   # "make a video of a painting": a video
        if _GENERATE_RULES[task].search(q):
            return task
    return None


def _modality(e: dict) -> str | None:
    k = str(e.get("kind") or "text")
    if k == "generate":
        m = e.get("modality")
        return str(m) if m in GENERATE_KINDS else None
    return k if k in GENERATE_KINDS else None


# -- rules ------------------------------------------------------------------------------------
_CODE_RULES = [
    (re.compile(r"```"), "code fence"),
    (re.compile(r"Traceback \(most recent call last\)|^\s+at [\w.$]+\(.*:\d+\)$|\bSegmentation fault\b", re.M),
     "stack trace"),
    (re.compile(r"^\s*(def|class|import|from \S+ import|#include|fn |func |public (static )?\w+|package |using )\b",
                re.M), "source code"),
    (re.compile(r"\b(function\s*\w*\s*\(|=>\s*\{|console\.log|printf\(|System\.out|SELECT\s.+\sFROM\s)", re.I | re.S),
     "source code"),
    (re.compile(r"[{};]\s*\n.*[{};]\s*\n.*[{};]", re.S), "code-shaped lines"),
]
_MATH_RULES = [
    (re.compile(r"\$[^$\n]+\$|\\(frac|int|sum|sqrt|lim|begin\{(equation|align)\})"), "LaTeX"),
    (re.compile(r"\b(solve|integral|derivative|differentiate|integrate|prove that|equation|eigen\w*|matrix)\b", re.I),
     "math words"),
    (re.compile(r"\d+(\.\d+)?\s*[-+*/^x×÷]\s*\d+(\.\d+)?\s*(=|\?|$)", re.M), "arithmetic"),
    (re.compile(r"\b[a-z]\s*\^\s*\d|\b\d*[a-z]\s*[-+]\s*\d+\s*=\s*\d", re.I), "an equation"),
]


# Signals strong enough to read anywhere in a message (pasted code, a stack trace, LaTeX); the
# weaker ones (words, arithmetic, an equation, the classifier) read only its question: the end
# of the message, after any pasted notes or attachment blocks, which say little about the ask.
_STRONG = {"code fence", "stack trace", "LaTeX"}
QUESTION_CHARS = 600


def question_of(text: str) -> str:
    """The part of a message that asks: after the last attachment block or blank line before the
    last QUESTION_CHARS characters."""
    t = text[text.rfind("</attachment>") + len("</attachment>"):] if "</attachment>" in text else text
    if len(t) > QUESTION_CHARS:
        tail = t[-QUESTION_CHARS:]
        cut = tail.find("\n\n")
        t = tail[cut + 2:] if 0 <= cut < len(tail) - 2 else tail
    return t


def rule_kind(text: str) -> tuple[str, str] | None:
    """(kind, reason) when a transparent rule fires, else None. Code rules first: code often
    holds arithmetic."""
    q = question_of(text)
    for rules, kind in ((_CODE_RULES, "code"), (_MATH_RULES, "math")):
        for rx, why in rules:
            if rx.search(text if why in _STRONG else q):
                return kind, why
    return None


# -- the classifier --------------------------------------------------------------------------
TRAINING = {
    "code": [
        "write a python function that reverses a linked list",
        "how do I fix this null pointer exception in java",
        "refactor this javascript to use async await",
        "why does my rust program not compile borrow checker error",
        "write a sql query to find duplicate rows",
        "implement binary search in c++",
        "explain this regex and fix it",
        "my react component re-renders too often how do I memoize it",
        "write a bash script that renames files in a folder",
        "convert this loop to a list comprehension",
        "what does this git error mean when I push",
        "write unit tests for this class with pytest",
        "how do I parse json in go",
        "optimize this pandas dataframe groupby",
        "debug why my api returns 500 on post",
        "write a dockerfile for a node app",
        "add type hints to this python module",
        "what is the time complexity of quicksort and implement it",
        "create a rest endpoint in flask that uploads a file",
        "the compiler says undefined reference to main",
        "write a kotlin data class with a builder",
        "fix the off by one error in this array index",
        "how do I install a package with pip in a virtual environment",
        "write a function to merge two sorted arrays",
        "explain closures in javascript with an example program",
        "sort a dictionary by value in python",
        "my code throws an index out of range error",
        "how do I read a csv file into a list",
        "split a string on commas and strip whitespace",
        "write a class for a bank account with deposit and withdraw methods",
        "why is my loop infinite",
        "call a rest api with an auth header",
        "what is the difference between a list and a tuple in python",
        "how do I free memory allocated with malloc",
        "compile and link a library with cmake",
    ],
    "math": [
        "what is the derivative of x squared times sine x",
        "solve for x when two x plus three equals eleven",
        "integrate one over x from one to e",
        "prove that the square root of two is irrational",
        "what is the probability of rolling two sixes",
        "find the eigenvalues of this two by two matrix",
        "how many ways can I arrange five books on a shelf",
        "what is fifteen percent of two hundred forty",
        "compute the limit of sine x over x as x goes to zero",
        "explain the pythagorean theorem with a proof",
        "what is the sum of the first hundred natural numbers",
        "factor the polynomial x cubed minus eight",
        "convert this fraction to a decimal and simplify it",
        "find the area of a circle with radius seven",
        "what is the expected value of this lottery",
        "solve this system of linear equations",
        "is one hundred one a prime number",
        "calculate compound interest on a loan at five percent",
        "what is the standard deviation of these numbers",
        "find the slope of the line through two points",
        "how do I compute the determinant of a matrix",
        "what is log base two of sixty four",
        "a train leaves at sixty miles per hour how long until",
        "geometry question about angles in a triangle",
        "what is the integral of e to the x",
        "how many minutes are in a week",
        "what is the average of these test scores",
        "what are the odds of drawing an ace from a deck of cards",
        "if a shirt costs twenty dollars after a quarter off what was the price",
        "what is the ratio of the sides of this triangle",
        "how many seconds are in a year",
        "convert fahrenheit to celsius for ninety degrees",
        "what is the square root of one hundred forty four",
        "estimate the volume of a sphere",
        "what fraction of the pizza is left",
    ],
    "chat": [
        "hi how are you today",
        "tell me a joke",
        "write a short poem about the sea",
        "what should I cook for dinner tonight",
        "summarize the plot of hamlet",
        "give me tips for a job interview",
        "what is the capital of france",
        "help me write an email to my landlord",
        "recommend a good book to read",
        "what's the weather usually like in lisbon in may",
        "explain how vaccines work in simple terms",
        "translate good morning into spanish",
        "write a birthday message for my sister",
        "what are the benefits of meditation",
        "plan a three day trip to rome",
        "who won the world cup in two thousand ten",
        "describe the history of the roman empire",
        "how do I stay motivated when working from home",
        "write a story about a dragon and a knight",
        "what is the difference between a crocodile and an alligator",
        "give me ideas for a team building event",
        "how can I improve my sleep",
        "thank you that was helpful",
        "draft a product description for a coffee mug",
        "what does this word mean",
        "explain the causes of the first world war",
        "hello there how is your day going",
        "what happened during the french revolution",
        "explain why the sky is blue",
        "suggest a name for my new puppy",
        "write me a haiku about autumn leaves",
        "what caused the fall of the berlin wall",
        "describe photosynthesis for a ten year old",
        "who was cleopatra",
        "what is a good gift for my father",
        "write a limerick about a cat",
        "how do I apologize to a friend",
        "what are some fun things to do this weekend",
        "describe the taste of a mango",
        "why do leaves change color in autumn",
    ],
}

_WORD = re.compile(r"[a-z]+|\d+|[^\sa-z\d]")
# Words that say nothing about the kind of a prompt (spelled-out numbers included: a history
# question about "world war one" is not arithmetic).
_STOP = frozenset("""a an the of to in on for and or is are was were be been it this that these those
what which who whom how why when where do does did can could would should will shall i me my you your
we our they their he she his her its with by from at as about into than then so if but not no yes
please tell give me us one two three four five six seven eight nine ten""".split())


def features(text: str) -> list[str]:
    """Lower-cased words, digits as <num>, and punctuation marks as tokens (code and math are
    punctuation-heavy), plus a few character-class markers."""
    t = text.lower()[:4000]
    out = []
    for w in _WORD.findall(t):
        if w.isdigit():
            out.append("<num>")
        elif len(w) == 1 and not w.isalpha():
            out.append(f"<p{w}>")
        elif w not in _STOP:
            out.append(w)
    if sum(c in "{}();[]=<>" for c in t) > 6:
        out.append("<symbols>")
    if "\n    " in text or "\n\t" in text:
        out.append("<indent>")
    return out


class NaiveBayes:
    """Multinomial naive Bayes with Laplace smoothing: small, transparent and deterministic."""

    def __init__(self, data: dict[str, list[str]] = TRAINING, alpha: float = 1.0):
        self.alpha = alpha
        self.kinds = list(data)
        self.counts = {k: Counter() for k in self.kinds}
        self.totals = Counter()
        n = sum(len(v) for v in data.values())
        self.prior = {k: math.log(len(v) / n) for k, v in data.items()}
        for k, texts in data.items():
            for x in texts:
                f = features(x)
                self.counts[k].update(f)
                self.totals[k] += len(f)
        self.vocab = set().union(*self.counts.values())

    def predict(self, text: str) -> tuple[str, float]:
        """(kind, probability)."""
        f = [w for w in features(text) if w in self.vocab]
        V = len(self.vocab)
        logp = {}
        for k in self.kinds:
            denom = math.log(self.totals[k] + self.alpha * V)
            logp[k] = self.prior[k] + sum(math.log(self.counts[k][w] + self.alpha) - denom for w in f)
        top = max(logp.values())
        z = sum(math.exp(v - top) for v in logp.values())
        best = max(self.kinds, key=lambda k: (logp[k], k == "chat"))
        return best, math.exp(logp[best] - top) / z


_CLASSIFIER: NaiveBayes | None = None


def classifier() -> NaiveBayes:
    global _CLASSIFIER
    if _CLASSIFIER is None:
        _CLASSIFIER = NaiveBayes()
    return _CLASSIFIER


def classify(text: str) -> tuple[str, str, float]:
    """(kind, reason, confidence) for a prompt's text."""
    r = rule_kind(text)
    if r is not None:
        return r[0], f"rule: {r[1]}", 1.0
    kind, p = classifier().predict(question_of(text))
    if kind != "chat" and p < CONFIDENT:
        return "chat", f"classifier: {kind} only p={p:.2f}", 1.0 - p
    return kind, f"classifier: {kind} p={p:.2f}", p


# -- what a model is good for ------------------------------------------------------------------
def capabilities(spec) -> set[str]:
    """Tags for a model: from its name (coder, math, vision words) and its manifest.json's
    "capabilities" list, when the converter or the owner wrote one."""
    name = (getattr(spec, "name", "") or "").lower()
    tags = {"chat"}
    if re.search(r"coder|(?<![a-z])code(?![a-z])|codestral", name):
        tags.add("code")
    if re.search(r"math|minerva|numina", name):
        tags.add("math")
    if re.search(r"(?<![a-z0-9])(vl|vision|llava|pixtral|idefics|smolvlm)(?![a-z0-9])", name):
        tags.add("vision")
    src = getattr(spec, "source_dir", None)
    if src:
        try:
            with open(os.path.join(src, "manifest.json")) as f:
                caps = json.load(f).get("capabilities")
            if isinstance(caps, list):
                tags |= {str(c).lower() for c in caps if isinstance(c, str)}
        except (OSError, ValueError, AttributeError):
            pass
    return tags


def size_of(spec) -> float:
    """A model's size in MB of experts (the capacity proxy that breaks ties: bigger answers code
    and math better)."""
    return float(getattr(spec, "expert_mb", 0.0) or 0.0) * len(getattr(spec, "expert_ids", ()) or ())


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):                    # OpenAI-style content blocks
        return "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
    return ""


def _has_image_blocks(messages: list) -> bool:
    for m in messages or ():
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list) and any(isinstance(b, dict) and str(b.get("type", "")).startswith("image") for b in c):
            return True
    return False


def is_image(name: str, mime: str | None) -> bool:
    return bool(mime and str(mime).lower().startswith("image/")) or str(name or "").lower().endswith(IMAGE_EXT)


class Orchestrator:
    def __init__(self, node):
        self.node = node
        self.sticky: OrderedDict[str, str] = OrderedDict()
        self.picks: deque = deque(maxlen=LOG_MAX)
        self.by_model: Counter = Counter()
        self.by_kind: Counter = Counter()
        self.by_phase: Counter = Counter()
        self._caps: dict[str, set] = {}

    @property
    def on(self) -> bool:
        return getattr(self.node.cfg, "orchestrator", "on") != "off"

    def _models(self):
        return getattr(self.node, "models", None)

    def caps(self, slug: str) -> set[str]:
        c = self._caps.get(slug)
        if c is None:
            c = self._caps[slug] = capabilities(self._models().specs[slug])
        return c

    def _for(self, kind: str) -> tuple[str, str]:
        """(model slug, reason) for a kind of prompt."""
        ms = self._models()
        if kind in ("code", "math"):
            tagged = [s for s in ms.names() if kind in self.caps(s)]
            if tagged:
                best = max(tagged, key=lambda s: (size_of(ms.specs[s]), s == ms.primary))
                return best, f"tagged {kind}"
            best = max(ms.names(), key=lambda s: (size_of(ms.specs[s]), s == ms.primary))
            return best, "largest model"
        return ms.primary, "primary model"

    @staticmethod
    def conversation_key(scope: str, messages: list) -> str | None:
        """Who asked and the conversation's first user message: a later turn of the same chat."""
        first = next((m for m in messages or () if isinstance(m, dict) and m.get("role") == "user"), None)
        if first is None:
            return None
        return hashlib.sha256(json.dumps([str(scope), _text_of(first.get("content"))[:8000]]).encode()).hexdigest()

    def pick(self, messages: list | None, files=None, phase: str = "send", scope: str = "") -> Pick:
        """The model for a chat that names none. `files`: [(name, bytes, mime)] as chatapi/context.rs decode_items
        gives them (only names and types are read). `phase`: read_ahead | send (for the log)."""
        t0 = time.perf_counter()
        p = self._pick(messages or [], files or [], scope)
        p.ms = round((time.perf_counter() - t0) * 1e3, 3)
        if phase == "send":
            key = self.conversation_key(scope, messages or [])
            if key is not None:
                self.sticky[key] = p.model
                self.sticky.move_to_end(key)
                while len(self.sticky) > STICKY_MAX:
                    self.sticky.popitem(last=False)
        self._log(p, phase)
        log.debug("orchestrator %s: %s (%s, %s)", phase, p.model, p.kind, p.reason)
        return p

    def _pick(self, messages: list, files: list, scope: str) -> Pick:
        ms = self._models()
        if ms is None or len(ms) <= 1:
            return Pick(ms.primary if ms is not None else "", "one", "one model on this node")
        if not self.on:
            return Pick(ms.primary, "one", "orchestrator off")
        if any(isinstance(m, dict) and m.get("role") == "assistant" for m in messages):
            key = self.conversation_key(scope, messages)
            had = self.sticky.get(key) if key is not None else None
            if had is not None and had in ms.engines:
                self.sticky.move_to_end(key)
                return Pick(had, "same", "same conversation")
        if any(is_image(n, mime) for n, _, mime in files) or _has_image_blocks(messages):
            vision = [s for s in ms.names() if "vision" in self.caps(s)]
            if vision:
                return Pick(max(vision, key=lambda s: size_of(ms.specs[s])), "image", "images: vision model")
            return Pick(ms.primary, "image", "images: no vision model here, captioned for the primary model")
        last = next((m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user"), None)
        text = _text_of(last.get("content")) if last else ""
        kind, why, conf = classify(text)
        model, how = self._for(kind)
        return Pick(model, kind, f"{why}; {how}", round(conf, 3))

    def generators(self) -> list[dict]:
        """Generate-model entries this node offers (node.generators)."""
        g = getattr(self.node, "generators", None) or ()
        return list(g() if callable(g) else g)

    def route(self, messages: list | None, files=None, phase: str = "send", scope: str = "") -> Pick:
        """Like pick, but a prompt that asks to make an image, a video or a sound may get a generate
        model: an installed, available registry entry of that kind (its `target` says how to run
        it: kind, op, api). Otherwise, or with none available, the text model pick would choose."""
        messages = messages or []
        last = next((m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user"), None)
        task = generate_task(_text_of(last.get("content"))) if last and self.on else None
        if task is not None:
            kind, _ = _TASKS[task]
            t0 = time.perf_counter()
            entries = [e for e in self.generators() if _modality(e) == kind
                       and e.get("task", task if kind != "audio" else None) in (task, None)]
            ready = [e for e in entries if e.get("installed", True) and e.get("available", True)]
            if ready:
                e = min(ready, key=lambda e: (not e.get("default_for_task"),
                                              float(e.get("weights_gb") or e.get("ram_gb") or 0.0), str(e["id"])))
                p = Pick(str(e["id"]), "generate", f"asks for {'an' if task[0] in 'aeiou' else 'a'} {task}: "
                         f"{e.get('name') or e['id']}", 1.0,
                         target={"kind": e.get("kind"), "modality": kind, "task": e.get("task") or task,
                                 **{k: e.get(k) for k in ("backend", "op", "api", "local_only", "service")}})
                p.ms = round((time.perf_counter() - t0) * 1e3, 3)
                self._log(p, phase)
                return p
            p = self.pick(messages, files, phase, scope)
            why = next((e.get("why_not") for e in entries if e.get("why_not")), None)
            p.reason = f"{p.reason}; no {task} model available here" + (f" ({str(why)[:120]})" if why else "")
            return p
        return self.pick(messages, files, phase, scope)

    def _log(self, p: Pick, phase: str) -> None:
        self.picks.append({"t": round(time.time(), 3), "phase": phase, **p.to_dict()})
        self.by_model[p.model] += 1
        self.by_kind[p.kind] += 1
        self.by_phase[phase] += 1

    def stats(self) -> dict:
        ms = self._models()
        return {"on": self.on, "models": ms.names() if ms is not None else [],
                "capabilities": {s: sorted(self.caps(s)) for s in (ms.names() if ms is not None else [])},
                "picks": sum(self.by_model.values()), "by_model": dict(self.by_model),
                "by_kind": dict(self.by_kind), "by_phase": dict(self.by_phase),
                "recent": list(self.picks)[-20:]}
