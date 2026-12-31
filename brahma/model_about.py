# SPDX-License-Identifier: AGPL-3.0-only
"""What each catalog model is good at and where it is weaker, in a sentence or two (Settings > Models).

Ships with the program, so Settings explains the models offline too. One entry per cli.PRESETS key. A line
here rests on something published or recorded: the maker's own scores and notes for the original model (its
model card or launch post, read 28 Dec 2026), or our own chats with Brahma's copy. The comment above an entry names it.
The scores themselves, each with its source, are on the model's leaderboard page (`link`).
"""
from __future__ import annotations

import json
import os

LEADERBOARD = "https://mybrahma.com/m/"         # + the catalog key

ABOUT = {
    # Card: AIME 2025 97.3, the best of the table's maths rows; LongBench v2 128K 51.1 (Qwen3.6-35B 59.4),
    # IFBench 64.3 (Gemma 4 26B 83.7). Ours: 37 of 38 everyday questions and 5 of 5 tool checks (25 Dec 2026).
    "minicpm5-15b": {
        "good": "Maths, everyday questions and using tools. A strong all-rounder for its size.",
        "weak": "Very long documents, and requests with many exact rules to follow. It works with text only."},
    # Card: 29 languages; MMLU 73.2, the best of its table; GPQA-Diamond 22.2, near the bottom of it.
    # Ours: wrong and sure of it in several chats, among them an invented Claude feature (24 Dec 2026).
    "marco-nano": {
        "good": "Quick chats on a small computer, in 29 languages. It knows a lot for its size.",
        "weak": "It can be wrong and sound sure, so check its facts. Hard science questions are beyond it. Text only."},
    # Card: DeepSWE 61.8, NL2Repo 51.7, AutomationBench-AA 57.9, each the best of its chart; Terminal Bench 4.1 21.2
    # and GPQA 86.9, both behind Qwen3.8-Flash-Next (24.2 and 91.7).
    "qwen4-35b": {
        "good": "Coding, office work and long jobs with many steps. It can read pictures.",
        "weak": "Long jobs in a terminal, where Qwen3.8 Flash Next, from the same maker, does better. It needs far more memory than the starter models."},
    # Card: DeepSWE 74.2, FrontierSWE v2 31.5; "Bias, Risks and Limitations": text only, always reasons,
    # lower relative scores on general knowledge and science.
    "ergo": {
        "good": "Large software projects and long coding jobs that a model works through on its own.",
        "weak": "General knowledge and science, by its maker's own account. It always reasons first, so simple questions take longer. Text only."},
    # Card: thinking and non-thinking modes, 100+ languages, creative writing and role-play; 32,768 tokens natively.
    "qwen3": {
        "good": "Reasoning, writing and conversation in more than 100 languages. It can think a problem through or answer straight away.",
        "weak": "Long documents: it was built to hold about 32,000 tokens at once, far fewer than newer models. Text only."},
    # Card: agentic coding and browser use, 256K tokens, no thinking mode; SWE-bench Verified 51.6 (the 480B: 69.6).
    "qwen3-coder-30b": {
        "good": "Writing code and finding its way around a large code base.",
        "weak": "Hard bugs in real projects: it fixes about half of its maker's test set. It has no thinking mode, and works with text only."},
    # Card: as qwen3's.
    "qwen3-235b": {
        "good": "Reasoning, code and writing in more than 100 languages. The large version of Qwen3 30B.",
        "weak": "Long documents: like Qwen3 30B, it was built to hold about 32,000 tokens at once. Text only."},
    # Card: SWE-bench Verified 73.4 and Terminal-Bench 2.0 51.5 (Qwen3.5-35B 70.0 and 40.5); HLE 21.4; VITA-Bench 35.6
    # (Gemma 4 31B 43.0).
    "qwen3.6-35b": {
        "good": "Fixing code in real projects, building web pages and working in a terminal.",
        "weak": "The hardest expert questions, and long errands that use many tools."},
    # Card and its chart: SWE-bench Verified 69.6, near Claude Sonnet 4's 70.4; no thinking mode.
    "qwen3-coder-480b": {
        "good": "Big coding jobs across a whole project. Much better at fixing real bugs than Qwen3 Coder 30B.",
        "weak": "It is made for code, has no thinking mode and works with text only."},
    # Card: Terminal-Bench 4.1 61.1, OSWorld V2.1 83.3; "still trails leading proprietary models"; THU-ResearchMath 65.7
    # (GPT 6.2 Sol 86.2).
    "deepseek-v4.1-flash": {
        "good": "Coding, long jobs in a terminal and working a computer's screen.",
        "weak": "Research-level maths, where the leading closed models are well ahead."},
    # Card: summaries, sorting and extracting text, 12 languages; MMLU 26.1, GSM8K 33.9, GPQA 0.
    "granite": {
        "good": "Short summaries, sorting text and pulling out facts, on almost any computer. It knows 12 languages.",
        "weak": "General knowledge, maths and reasoning, where its scores are low. Text only."},
    # Card: as granite's; MMLU 52.2, GSM8K 49.0.
    "granite3b": {
        "good": "Summaries, sorting text and answering from a document you give it. It knows 12 languages.",
        "weak": "Maths and hard questions: it gets about half of its maker's school maths problems right. Text only."},
    # Card and the maker's post: on a par with Qwen1.5-7B; English; a 2024 model with few published scores.
    "qwen": {
        "good": "Simple chat in English.",
        "weak": "It is an early model from 2024, and its maker's newer ones have moved well past it. Text only."},
}


def about(key: str | None) -> dict | None:
    """{good, weak, link} of a catalog model, None for any other."""
    a = ABOUT.get(key or "")
    return a and {**a, "link": LEADERBOARD + key}


def key_of(model_dir: str) -> str | None:
    """The catalog key of an installed model: by the source its manifest.json names, or by its folder's name when it
    names none. Someone's own version of a catalog model lands in a folder of the same name, so the source decides.
    None for a model of the owner's own, a personal copy (personal.py) included."""
    from .cli import PRESETS
    try:
        with open(os.path.join(model_dir, "manifest.json"), encoding="utf-8") as f:
            man = json.load(f)
    except (OSError, ValueError):
        man = {}
    if not isinstance(man, dict) or "personal" in man:
        return None
    field, value = ("hub", man["source"]) if man.get("source") else ("dir", os.path.basename(model_dir.rstrip("/\\")))
    return next((k for k, p in PRESETS.items() if p[field] == value), None)
