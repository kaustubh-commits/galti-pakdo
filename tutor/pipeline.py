"""The verify-then-tutor pipeline.

1. transcribe()  - vision LLM copies the page EXACTLY (mistakes included) + line boxes
2. (student confirms / edits the transcription in the UI)
3. solve()       - reference answer; SymPy re-solves it whenever the question is an equation
4. diagnose()    - SymPy finds where the answer set first changes; the LLM may only move the
                   error EARLIER onto a line SymPy could not check. It also writes the hint ladder.
5. tutor_turn()  - one Socratic reply at the current hint level, then a leak guard
"""
from __future__ import annotations

import io
import json
import re

import sympy as sp
from PIL import Image

from . import layout, verify
from .llm import ask_json

LANG_STYLE = {
    "English": "simple English for a Class 10 student",
    "Hinglish": "Hinglish (Hindi written in Roman letters mixed with English, the way Indian teachers talk, e.g. 'Line 2 dhyaan se dekho')",
    "हिंदी": "simple Hindi in Devanagari script (keep maths symbols as they are)",
}

# ---------------------------------------------------------------- 1. transcription
TRANSCRIBE_PROMPT = """You are an exact transcriber of a Class 10 student's handwritten maths.

Copy what is written EXACTLY, including every mistake. NEVER correct, complete or improve
the student's work. If the student wrote 3 + 20*5 when it should be 3 + 19*5, you write 3 + 20*5.
Skip crossed-out text.

Return JSON:
{
  "question": "the printed/written question, as text",
  "lines": [
    {
      "line_no": 1,
      "text": "the line exactly as written, plain text with ^ for powers",
      "sympy": "the same line as a SymPy-parsable string: use * for multiply, ** for powers, = for equals. Name subscripted terms as single words like a20, a_n, S10. If the line is words only, use an empty string.",
      "box_2d": [ymin, xmin, ymax, xmax]
    }
  ]
}
box_2d is the bounding box of that line on the image, normalised to 0-1000.
Include only the student's working lines in "lines" (not the question)."""


def transcribe(image_jpeg: bytes) -> dict:
    """Vision LLM reads the page; then deterministic code cleans up after it.

    Post-processing is code (not prompt changes) so the cached model output stays valid:
    - question: drop LaTeX '$' the model sometimes adds
    - sympy:    if the model's machine form is unusable (e.g. 'Eq(x, [2, 3])'), use the
                line as written; annotations like '(divide by x)' are stripped first
    - boxes:    snapped onto the real ink bands of the photo (layout.snap_boxes)
    """
    data = ask_json(TRANSCRIBE_PROMPT, image_jpeg, temperature=0.0)
    data["question"] = (data.get("question") or "").replace("$", "").strip()   # prose: only drop LaTeX
    lines = data.get("lines", [])
    for i, ln in enumerate(lines, start=1):
        ln.setdefault("line_no", i)
        ln.setdefault("box_2d", None)
        ln["sympy"] = verify.checkable(ln.get("sympy", ""), ln.get("text", ""))
    img = Image.open(io.BytesIO(image_jpeg)).convert("RGB")
    data["lines"], data["box_note"] = layout.snap_boxes(img, lines, bool(data["question"]))
    return data


# ---------------------------------------------------------------- 3. reference solve
SOLVE_PROMPT = """Solve this Class 10 maths question carefully. Do not look at any student work.

Question: {question}

Return JSON:
{{
  "target": "the single unknown being found, as a SymPy symbol name (e.g. x, a20, S10)",
  "question_sympy": "the question's main equation as a SymPy string if it is an equation to solve (e.g. 2*x**2 = 6*x), else empty string",
  "givens": {{"symbol": "value"}}  (known quantities, e.g. {{"a": "3", "d": "5", "n": "20"}} for an AP; empty if none),
  "answers": ["each correct value of target as a SymPy string"],
  "solution_outline": ["short correct steps"]
}}"""


def solve(question: str) -> dict:
    ref = ask_json(SOLVE_PROMPT.format(question=question), temperature=0.0)
    ref.setdefault("givens", {})
    ref["verified_by_sympy"] = False
    qs = ref.get("question_sympy") or ""
    if "=" in qs:
        try:  # the question is an equation: trust SymPy's answer over the LLM's
            sols = verify.solution_set(verify.parse(qs, (ref["target"],)), sp.Symbol(ref["target"]))
            if sols is not None:
                ref["answers"] = [str(s) for s in sorted(sols, key=lambda v: float(v))]
                ref["verified_by_sympy"] = True
        except Exception:  # noqa: BLE001
            pass
    return ref


# ---------------------------------------------------------------- 4. diagnosis
DIAGNOSE_PROMPT = """You are an expert Indian maths teacher diagnosing a Class 10 student's attempt.

Question: {question}
Correct answer(s) for {target}: {answers}
Student's lines (exactly as written):
{lines}

A symbolic checker (SymPy) tested every line. A line is "wrong" if it changes the set of answers.
{sympy_report}

Rules:
- The FIRST wrong line must be one of these candidates: {candidates}.
  (SymPy's first wrong line, or an earlier line SymPy could not check.)
- Find the misconception behind it (e.g. "divided both sides by x and lost the root x = 0",
  "used a + nd instead of a + (n-1)d").
- Write hints that NEVER state the final answer and NEVER write the corrected line.
  Each hint is short (max 2 sentences), warm, and in {lang}.

Return JSON:
{{
  "first_error_line": <line number from the candidates>,
  "error_type": "one of: careless, misconception, wrong_formula, sign_error, lost_solution, arithmetic, misread_question",
  "misconception": "short label, English",
  "teacher_note": "1-2 sentences in English explaining exactly what went wrong (for the teacher view)",
  "ladder": {{
    "L1_point": "point at the line and ask ONE guiding question about it",
    "L2_check": "switch representation: ask the student to test a concrete number or substitute back into the original to SEE the problem",
    "L3_concept": "a tiny explanation of the idea they are missing, ending with a question",
    "L4_simpler": "a simpler parallel problem with different numbers that has the same trap; ask them to solve it",
    "L5_example": "a fully worked example with DIFFERENT numbers showing the right method, then ask them to redo their own line"
  }},
  "praise_specific": "what they did RIGHT in their attempt (1 sentence, {lang})",
  "challenge": "a slightly harder follow-up question for a student who fixes it quickly ({lang})"
}}"""


def diagnose(question: str, lines: list[dict], ref: dict, lang: str) -> dict:
    sym_lines = [ln.get("sympy") or ln.get("text", "") for ln in lines]
    checks = verify.check_lines(sym_lines, ref["target"], ref["answers"], ref.get("givens"))
    sym_first = verify.first_error(checks)

    if sym_first is None and all(c.status == "ok" for c in checks):
        return {"all_correct": True, "checks": checks, "first_error_line": None, "confidence": "high"}
    if sym_first is None and checks and checks[-1].status == "ok" and checks[-1].solutions:
        # nothing provably wrong AND the final answer is right: some middle line was just
        # written in a way SymPy can't read. Blaming one of them would be guessing, and
        # wrongly blaming a correct line is worse than saying nothing.
        return {"all_correct": True, "checks": checks, "first_error_line": None, "confidence": "high"}

    # candidate lines: SymPy's first wrong line + any unverifiable lines before it
    stop = sym_first.line_no if sym_first else len(checks)
    candidates = [c.line_no for c in checks if c.line_no < stop and c.status == "unverifiable"]
    if sym_first:
        candidates.append(sym_first.line_no)

    report = "\n".join(f"  line {c.line_no}: {c.status}" + (f" ({c.detail})" if c.detail else "") for c in checks)
    prompt = DIAGNOSE_PROMPT.format(
        question=question, target=ref["target"], answers=", ".join(ref["answers"]),
        lines="\n".join(f"  line {i}: {ln.get('text','')}" for i, ln in enumerate(lines, 1)),
        sympy_report=report, candidates=candidates, lang=LANG_STYLE[lang],
    )
    d = ask_json(prompt, temperature=0.2)

    # arbitration: never accept a line outside the candidates
    chosen = d.get("first_error_line")
    if chosen not in candidates:
        chosen = sym_first.line_no if sym_first else candidates[0]
    d["first_error_line"] = chosen
    if sym_first and chosen == sym_first.line_no:
        d["confidence"] = "high"          # SymPy proved this line changes the answer
    elif sym_first:
        d["confidence"] = "medium"        # LLM moved it earlier, onto a line SymPy couldn't check
    else:
        d["confidence"] = "low"           # SymPy found nothing provably wrong
    d["checks"] = checks
    d["all_correct"] = False
    return d


# ---------------------------------------------------------------- 5. tutoring turns
TUTOR_PROMPT = """You are a patient Class 10 maths tutor for Seekho. You NEVER give the final answer
and NEVER write the corrected line for the student. You guide them to find it themselves.

Question: {question}
Student's wrong line (line {line_no}): {wrong_line}
What went wrong (secret, for you only): {teacher_note}
Correct answer (secret, NEVER reveal): {answers}

Conversation so far:
{history}

Student just said: "{message}"
{extra}
Current teaching move to use (adapt it to what the student said): {move}

Reply in {lang}. Max 3 short sentences. End with exactly one question.
If the student's message contains a new attempt at their line as maths, copy it to "proposed_fix".

Return JSON:
{{
  "intent": "one of: attempt, confused, asks_for_answer, answer_to_question, other",
  "proposed_fix": "maths string of the student's new attempt, or empty",
  "reply": "your reply"
}}"""

LEVELS = ["L1_point", "L2_check", "L3_concept", "L4_simpler", "L5_example"]
CONFUSED_WORDS = re.compile(r"samajh nahi|samjh nahi|nahi pata|don'?t (get|understand|know)|confus|\?\?|help|kya\b", re.I)


def leaks_answer(reply: str, ref: dict) -> bool:
    """True if the reply gives away the full final answer."""
    t = ref["target"]
    answers = ref["answers"]
    norm = reply.replace(" ", "").replace("*", "")
    if re.search(r"answer\s*(is|hai)", reply, re.I):
        return True
    if len(answers) == 1:
        return re.search(rf"(?<![\d.]){re.escape(answers[0])}(?![\d.])", reply) is not None
    return all(f"{t}={a}" in norm for a in answers)


def tutor_turn(state: dict, message: str, lang: str) -> dict:
    """One student message -> one tutor reply. `state` is mutated (level, counters)."""
    ref, diag = state["ref"], state["diag"]
    line_no = diag["first_error_line"]
    wrong_line = state["lines"][line_no - 1].get("text", "")
    extra = ""

    # 1. Did the student type maths? SymPy checks it before anyone praises anything.
    if verify.looks_like_math(message, ref["target"]):
        ok, why = verify.check_fix(message, ref["target"], ref["answers"], ref.get("givens"))
        if ok:
            return _success(state)
        state["wrong_fixes"] += 1
        state["level"] = min(state["level"] + 1, len(LEVELS) - 1)
        extra = f"SymPy checked their new attempt: still wrong ({why}). Don't say what the right line is."

    elif CONFUSED_WORDS.search(message):
        state["confused"] += 1
        state["level"] = min(state["level"] + 1, len(LEVELS) - 1)

    history = "\n".join(f"{m['role']}: {m['content']}" for m in state["messages"][-8:])
    prompt = TUTOR_PROMPT.format(
        question=state["question"], line_no=line_no, wrong_line=wrong_line,
        teacher_note=diag.get("teacher_note", ""), answers=", ".join(ref["answers"]),
        history=history, message=message, extra=extra,
        move=diag["ladder"][LEVELS[state["level"]]], lang=LANG_STYLE[lang],
    )
    out = ask_json(prompt, temperature=0.4)

    # 2. The model may have extracted an attempt from words ("x = 0 bhi ho sakta hai")
    fix = (out.get("proposed_fix") or "").strip()
    if fix and verify.looks_like_math(fix, ref["target"]):
        ok, _ = verify.check_fix(fix, ref["target"], ref["answers"], ref.get("givens"))
        if ok:
            return _success(state)

    if out.get("intent") == "confused" and not CONFUSED_WORDS.search(message):
        state["confused"] += 1
        state["level"] = min(state["level"] + 1, len(LEVELS) - 1)

    # 3. Leak guard: never let the answer slip out; fall back to the pre-written hint
    reply = out.get("reply", "")
    if leaks_answer(reply, ref):
        state["leaks_blocked"] += 1
        reply = diag["ladder"][LEVELS[state["level"]]]
    return {"reply": reply, "level": LEVELS[state["level"]], "solved": False}


def _success(state: dict) -> dict:
    state["solved"] = True
    quick = state["wrong_fixes"] == 0 and state["confused"] == 0 and state["level"] <= 1
    state["profile"] = "quick" if quick else "needed support"
    d = state["diag"]
    if quick:
        reply = f"✅ {d.get('praise_specific', '')}\n\n🚀 {d.get('challenge', '')}"
    else:
        reply = (f"✅ Shabaash! You fixed it yourself. {d.get('praise_specific', '')}\n\n"
                 f"Remember this trap: **{d.get('misconception', '')}**.")
    return {"reply": reply, "level": "solved", "solved": True}


def new_state(question: str, lines: list[dict], ref: dict, diag: dict) -> dict:
    return {"question": question, "lines": lines, "ref": ref, "diag": diag,
            "level": 0, "wrong_fixes": 0, "confused": 0, "leaks_blocked": 0,
            "solved": False, "messages": []}


def debug_json(obj) -> str:
    return json.dumps(obj, default=lambda o: o.__dict__ if hasattr(o, "__dict__") else str(o),
                      indent=2, ensure_ascii=False)
