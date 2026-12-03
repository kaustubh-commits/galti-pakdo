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
import random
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
        d["confidence"] = "low"           # SymPy found nothing provably wrong: no red box
    d["checks"] = checks
    d["all_correct"] = False

    # the values the student's wrong line had, and the ones it lost (e.g. had {3}, lost {0})
    d["student_values"] = [str(v) for v in checks[chosen - 1].solutions]
    d["missing"] = [a for a in ref["answers"] if a not in d["student_values"]]

    # the pre-written hints are LLM output too: screen them with the same leak guard.
    # (On Aman's page the model's own L2 said "put x = 0 into the equation".)
    ladder = d.setdefault("ladder", {})
    d["ladder_replaced"] = []
    for k in LEVELS:
        if not ladder.get(k) or leaks_answer(ladder[k], ref, d["missing"]):
            ladder[k] = SAFE_LADDER[lang][k]
            d["ladder_replaced"].append(k)
    if leaks_answer(d.get("praise_specific", ""), ref, d["missing"]):
        d["praise_specific"] = ""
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
# what a stuck student actually types (Hinglish + English). Not "kya": "x = 0 hoga kya?" is an idea, not confusion.
CONFUSED_WORDS = re.compile(
    r"samajh?\s*nahi|samjh?\s*nahi|nahi\s*samjh|pata\s*nahi|nahi\s*pata|nahi\s*aata|kuch\s*nahi\s*samajh|"
    r"don'?t\s*(get|understand|know)|no\s*idea|confus|\?\?|\bhelp\b|i'?m\s*lost|समझ\s*नहीं|पता\s*नहीं", re.I)

# Fallback hints, used when a hint the model wrote would give the answer away. Generic on
# purpose: they never contain a number, so they can never leak one.
SAFE_LADDER = {
    "English": {
        "L1_point": "Look at the boxed line and the line just above it. What exactly did you do to get from one to the other?",
        "L2_check": "Go back to the original question and test that step with an easy number of your own. Is everything that was true before still true after the step?",
        "L3_concept": "A correct step keeps every answer of the problem: none lost, none added. Which part of your step could have changed the answers?",
        "L4_simpler": "Try the same kind of step on a much smaller problem with easy numbers. What happens to the answers there?",
        "L5_example": "Redo only the boxed line, slowly, writing every tiny step on its own line. Which tiny step are you least sure about?",
    },
    "Hinglish": {
        "L1_point": "Box wali line aur uske just upar wali line dekho. Ek se doosri tak aane ke liye aapne exactly kya kiya?",
        "L2_check": "Original question pe wapas jao aur us step ko apne kisi easy number se test karo. Jo pehle sach tha, kya woh step ke baad bhi sach hai?",
        "L3_concept": "Sahi step mein question ke saare answers bache rehte hain: na koi khota hai, na koi naya aata hai. Aapke step ka kaunsa hissa answers badal sakta tha?",
        "L4_simpler": "Yahi step ek chhote, easy numbers wale question pe try karo. Wahan answers ke saath kya hota hai?",
        "L5_example": "Sirf box wali line dobara karo, dheere dheere, har chhota step alag line pe. Kis chhote step pe aapko sabse kam bharosa hai?",
    },
    "हिंदी": {
        "L1_point": "बॉक्स वाली लाइन और उसके ठीक ऊपर वाली लाइन देखिए। एक से दूसरी तक आने के लिए आपने ठीक-ठीक क्या किया?",
        "L2_check": "मूल प्रश्न पर वापस जाइए और उस स्टेप को अपनी किसी आसान संख्या से जाँचिए। जो पहले सही था, क्या वह स्टेप के बाद भी सही है?",
        "L3_concept": "सही स्टेप में प्रश्न के सभी उत्तर बने रहते हैं: न कोई खोता है, न कोई नया आता है। आपके स्टेप का कौन-सा हिस्सा उत्तर बदल सकता था?",
        "L4_simpler": "यही स्टेप आसान संख्याओं वाले एक छोटे प्रश्न पर आज़माइए। वहाँ उत्तरों के साथ क्या होता है?",
        "L5_example": "सिर्फ़ बॉक्स वाली लाइन दोबारा कीजिए, धीरे-धीरे, हर छोटा स्टेप अलग लाइन पर। किस छोटे स्टेप पर आपको सबसे कम भरोसा है?",
    },
}

# Fixed replies for moments SymPy has already decided: no LLM call needed (saves quota,
# and the tutor can't get the verdict wrong).
MSG = {
    "English": {
        "locate": "Your answer doesn't match yet. Before I show you anything: which line do you think went wrong?",
        "no_idea": "No idea",
        "loc_found": "You found it yourself: line {n}.",
        "loc_before": "Line {p} is actually correct, good work there. The first line that goes wrong is line {n} (red box).",
        "loc_before_unsure": "I couldn't fully check line {p}, but line {n} (red box) is the first line I can prove changes the answer.",
        "loc_after": "Line {p} is wrong too, but the problem starts earlier, at line {n} (red box). Everything after it follows from that one step.",
        "loc_none": "No problem, that's what I'm here for. The first line that goes wrong is line {n} (red box).",
        "loc_low": "I can't prove which line is wrong here, so let's check together. Compare line {p} with line {q}, step by step: what changed between them?",
        "explain": "\n\nOne last thing: in one line, in your own words, why did line {n} go wrong?",
        "explained": "Thank you. I've saved that in your notebook, so next time we'll watch for this trap together.",
        "line_fixed": "Yes, that line is right now, and you fixed it yourself. Keep going from your new line: what is the final answer?",
        "keep_going": "That's correct too. One more step: write {t} = … with just numbers.",
        "progress": "Yes, {found} works, and it wasn't in your answer before. Now write your line again so that no solution gets lost.",
        "solved_quick": "Correct, all on your own. {praise}\n\nTry this one next: {challenge}",
        "solved_support": "You got there yourself. {praise}\n\nRemember this trap: **{trap}**.",
    },
    "Hinglish": {
        "locate": "Aapka answer abhi match nahi kar raha. Main kuch batau usse pehle: aapko kaunsi line galat lagti hai?",
        "no_idea": "Pata nahi",
        "loc_found": "{lead} Galti line {n} mein hi hai.",
        "loc_before": "Line {p} toh bilkul sahi hai, wahan achha kaam kiya. Pehli galti line {n} mein hai (red box dekho).",
        "loc_before_unsure": "Line {p} ko main poori tarah check nahi kar paaya, par line {n} (red box) pehli line hai jo answer badal deti hai.",
        "loc_after": "Line {p} bhi galat hai, par galti usse pehle shuru hoti hai: line {n} (red box). Uske baad sab usi ek step se aaya hai.",
        "loc_none": "Koi baat nahi, isiliye toh main hoon. Pehli galti line {n} mein hai (red box).",
        "loc_low": "Yahan main pakka nahi bata sakta kaunsi line galat hai, toh saath mein check karte hain. Line {q} aur line {p} ko step by step milao: dono ke beech kya badla?",
        "explain": "\n\nBas ek aakhri cheez: ek line mein, apne shabdon mein batao, line {n} mein galti kyun hui thi?",
        "explained": "Shukriya. Yeh aapki notebook mein save ho gaya, agli baar hum is trap pe saath mein nazar rakhenge.",
        "line_fixed": "Haan, ab yeh line sahi hai, aur aapne khud theek ki. Ab isi nayi line se aage chalo: final answer kya aayega?",
        "keep_going": "Yeh bhi sahi hai. Bas ek step aur: {t} = … sirf numbers mein likho.",
        "progress": "{lead} {found} bhi sahi hai, aur yeh pehle aapke answer mein nahi tha. Ab apni line dobara aise likho ki koi solution na chhoote.",
        "solved_quick": "{lead} {praise}\n\nAb yeh try karo: {challenge}",
        "solved_support": "{lead} {praise}\n\nYeh trap yaad rakhna: **{trap}**.",
    },
    "हिंदी": {
        "locate": "आपका उत्तर अभी मेल नहीं खा रहा। मैं कुछ बताऊँ उससे पहले: आपको कौन-सी लाइन गलत लगती है?",
        "no_idea": "पता नहीं",
        "loc_found": "आपने खुद पकड़ा: गलती लाइन {n} में ही है।",
        "loc_before": "लाइन {p} तो बिल्कुल सही है, वहाँ अच्छा काम किया। पहली गलती लाइन {n} में है (लाल बॉक्स देखिए)।",
        "loc_before_unsure": "लाइन {p} को मैं पूरी तरह जाँच नहीं पाया, पर लाइन {n} (लाल बॉक्स) पहली लाइन है जो उत्तर बदल देती है।",
        "loc_after": "लाइन {p} भी गलत है, पर गलती उससे पहले शुरू होती है: लाइन {n} (लाल बॉक्स)। उसके बाद सब उसी एक स्टेप से आया है।",
        "loc_none": "कोई बात नहीं, इसीलिए तो मैं हूँ। पहली गलती लाइन {n} में है (लाल बॉक्स)।",
        "loc_low": "यहाँ मैं पक्का नहीं कह सकता कि कौन-सी लाइन गलत है, तो साथ में जाँचते हैं। लाइन {q} और लाइन {p} को स्टेप-दर-स्टेप मिलाइए: दोनों के बीच क्या बदला?",
        "explain": "\n\nबस एक आखिरी बात: एक लाइन में, अपने शब्दों में बताइए, लाइन {n} में गलती क्यों हुई थी?",
        "explained": "धन्यवाद। यह आपकी नोटबुक में सेव हो गया, अगली बार हम इस जाल पर साथ में नज़र रखेंगे।",
        "line_fixed": "हाँ, अब यह लाइन सही है, और आपने खुद ठीक की। अब इसी नई लाइन से आगे बढ़िए: अंतिम उत्तर क्या आएगा?",
        "keep_going": "यह भी सही है। बस एक स्टेप और: {t} = … सिर्फ़ संख्याओं में लिखिए।",
        "progress": "बिल्कुल, {found} भी सही है, और यह पहले आपके उत्तर में नहीं था। अब अपनी लाइन दोबारा ऐसे लिखिए कि कोई हल न छूटे।",
        "solved_quick": "सही उत्तर, पूरी तरह खुद से। {praise}\n\nअब यह कीजिए: {challenge}",
        "solved_support": "शाबाश, आप खुद वहाँ तक पहुँचे। {praise}\n\nयह जाल याद रखिए: **{trap}**।",
    },
}

# Hinglish only: the lines a desi teacher actually says. English and Hindi stay plain.
# Never used on a wrong attempt or when the student is stuck: there it's warmth, no jokes.
LEADS = {
    "loc_found": ["Sahi pakde hain!", "Ekdum sahi line pakdi!"],
    "progress": ["Arre waah, aadha kaam ho gaya!", "Arre waah, sahi raaste pe ho!"],
    "solved_quick": ["Kya baat hai! Ekdum jhakaas.", "Bhai ne toh kamaal kar diya!", "Ekdum first class!"],
    "solved_support": ["Dekha? Ho gaya na! Shabaash.", "Dekha, mehnat rang laayi! Shabaash.", "Dekha? Aap kar sakte ho! Shabaash."],
    "warm": ["Koi nahi, ek baar aur dekhte hain.", "Koi baat nahi, saath mein dekhte hain."],
}


def _lead(state: dict, moment: str) -> str:
    """Pick one of 2-3 lines for a moment, so it doesn't feel scripted. Seeded by the
    question, the moment and how far the chat has got, so a demo replay is identical."""
    rng = random.Random(f"{state.get('question', '')}|{moment}|{len(state.get('messages', []))}")
    return rng.choice(LEADS[moment])


def _math_segments(text: str, target: str, givens: dict | None) -> list[str]:
    """Pull equation-looking pieces out of a sentence, e.g. '3x(x - 3) = 0' from Hinglish text."""
    names = sorted({target, *(givens or {}).keys()}, key=len, reverse=True)
    name = "|".join(rf"(?<![A-Za-z]){re.escape(n)}(?![A-Za-z])" for n in names)
    tok = rf"(?:{name}|\d+(?:\.\d+)?|[+\-*/^()²×−\s])"
    return [m.group(0).strip() for m in re.finditer(rf"{tok}+=(?:{tok})+", text)]


def leaks_answer(reply: str, ref: dict, missing: list[str] | None = None) -> bool:
    """True if the reply gives the answer away. Blocks:
    - 'the answer is …'
    - the single final value (Riya: 98)
    - any value the student has LOST, as 'x = 0' (Aman) -- finding it is the whole lesson
    - a corrected line: any equation in the reply whose solution set IS the answer
      (e.g. a 'different numbers' example that happens to have the same roots)
    """
    if not reply:
        return False
    t, answers, givens = ref["target"], ref["answers"], ref.get("givens")
    if re.search(r"answer\s*(is|hai|=)|उत्तर\s*है", reply, re.I):
        return True
    # (?!\.?\d): a full stop may follow the number ("…is 98."), a decimal digit may not
    if len(answers) == 1 and re.search(rf"(?<![\d.]){re.escape(answers[0])}(?!\.?\d)", reply):
        return True
    for v in (missing or []):
        if re.search(rf"(?<![A-Za-z]){re.escape(t)}\s*=\s*{re.escape(v)}(?!\.?\d)", reply):
            return True
    norm = reply.replace(" ", "").replace("*", "")
    if len(answers) > 1 and all(f"{t}={a}" in norm for a in answers):
        return True
    ref_set = {sp.nsimplify(verify.parse(a)) for a in answers}
    for seg in _math_segments(reply, t, givens):
        try:
            vals = verify.claimed_values(seg, t, givens)
        except Exception:  # noqa: BLE001
            continue
        if vals and {sp.nsimplify(v) for v in vals} == ref_set:
            return True
    return False


def _event(state: dict, what: str) -> None:
    """Adaptation trail: every signal and what the tutor did about it (shown to the teacher)."""
    state["events"].append(f"{what} → {state['phase']} · {LEVELS[state['level']]}")


def _deeper(state: dict, why: str) -> None:
    state["level"] = min(state["level"] + 1, len(LEVELS) - 1)
    _event(state, why)


def _judge_attempt(state: dict, attempt: str, lang: str, from_model: bool = False) -> dict | None:
    """SymPy decides what a typed attempt means. Returns a finished reply, or None to let
    the LLM answer (after a wrong attempt, with SymPy's verdict passed in state['_extra'])."""
    ref = state["ref"]
    t = ref["target"]
    status, why = verify.check_fix(attempt, t, ref["answers"], ref.get("givens"), state["already"])
    m = MSG[lang]
    if status == "ok":
        if verify.is_final_answer(attempt, t):
            return _success(state, lang)
        if state["phase"] == "fix":
            state["phase"] = "final"
            state["fixed_line"] = attempt
            _event(state, f"fixed the line: {attempt}")
            return {"reply": m["line_fixed"], "solved": False}
        _event(state, f"correct step: {attempt}")
        return {"reply": m["keep_going"].format(t=t), "solved": False}
    if status == "progress":
        found = sorted(set(verify.claimed_values(attempt, t, ref.get("givens"))) - set(map(sp.nsimplify, state["already"])), key=str)
        state["already"] = sorted({*state["already"], *map(str, found)}, key=str)
        state["missing"] = [a for a in ref["answers"] if a not in state["already"]]
        _event(state, f"found {t} = {', '.join(map(str, found))} (progress, no penalty)")
        return {"reply": m["progress"].format(found=", ".join(f"{t} = {v}" for v in found),
                                              lead=_lead(state, "progress")), "solved": False}
    if from_model:
        return None              # don't punish twice for something the model paraphrased
    state["wrong_fixes"] += 1
    state["_warm"] = True
    _deeper(state, f"tried {attempt}: SymPy says {why}")
    state["_extra"] = f"SymPy checked their new attempt '{attempt}': still not right ({why}). Don't say what the right line is."
    return None


def tutor_turn(state: dict, message: str, lang: str) -> dict:
    """One student message -> one tutor reply. `state` is mutated (level, counters, trail)."""
    ref, diag = state["ref"], state["diag"]
    t = ref["target"]
    line_no = diag["first_error_line"]
    wrong_line = state["lines"][line_no - 1].get("text", "")
    state["_extra"] = ""
    state["_warm"] = False
    level_before = state["level"]

    # 1. Did the student type maths? SymPy checks it before anyone praises anything.
    if verify.looks_like_math(message, t):
        done = _judge_attempt(state, message, lang)
        if done:
            return done
    elif CONFUSED_WORDS.search(message):
        state["confused"] += 1
        state["_warm"] = True
        _deeper(state, f'said "{message[:40]}"')

    extra = state["_extra"]
    if state["phase"] == "final":
        extra += (f"\nThe student has ALREADY fixed line {line_no} correctly (new line: {state['fixed_line']}). "
                  "Now help them carry on from it to the final answer, without giving the answer.")
    if state["missing"]:
        extra += f"\nNEVER write or hint the exact value(s) {', '.join(state['missing'])}: finding them is the student's job."

    history = "\n".join(f"{m['role']}: {m['content']}" for m in state["messages"][-8:])
    prompt = TUTOR_PROMPT.format(
        question=state["question"], line_no=line_no, wrong_line=wrong_line,
        teacher_note=diag.get("teacher_note", ""), answers=", ".join(ref["answers"]),
        history=history, message=message, extra=extra,
        move=diag["ladder"][LEVELS[state["level"]]], lang=LANG_STYLE[lang],
    )
    out = ask_json(prompt, temperature=0.4)

    # 2. The model may have pulled an attempt out of words ("x = 0 bhi ho sakta hai")
    fix = (out.get("proposed_fix") or "").strip()
    if fix and fix != message and verify.looks_like_math(fix, t):
        done = _judge_attempt(state, fix, lang, from_model=True)
        if done:
            return done

    # the model's reading of the mood counts only if SymPy/keywords didn't already escalate
    if out.get("intent") == "confused" and state["level"] == level_before:
        state["confused"] += 1
        _deeper(state, "sounded stuck (model read it as confused)")

    # 3. Leak guard: never let the answer slip out; fall back to the (screened) hint
    reply = out.get("reply", "")
    if leaks_answer(reply, ref, state["missing"]):
        state["leaks_blocked"] += 1
        state["events"].append("tutor reply would have leaked the answer → replaced by hint")
        reply = diag["ladder"][LEVELS[state["level"]]]
    if state.pop("_warm", False) and lang == "Hinglish":
        reply = f"{_lead(state, 'warm')} {reply}"
    return {"reply": reply, "level": LEVELS[state["level"]], "solved": False}


def self_locate(state: dict, pick: int | None, lang: str) -> str:
    """'Pehle khud pakdo': before any hint, the student says which line they think broke.

    What they pick is the first adaptation signal, and it costs no API call:
      picked the right line          -> light touch, start at L1
      picked an earlier, correct line -> tell them it IS correct (protect trust in good work), L1
      picked a later line / no idea   -> start one level deeper, at L2
      SymPy isn't sure (low)          -> no red box at all; compare two lines together
    Returns the tutor's opening message.
    """
    diag, m = state["diag"], MSG[lang]
    n = diag["first_error_line"]
    state["picked"] = pick
    if diag["confidence"] == "low":
        p = pick or n
        state["self_located"] = None
        _event(state, f"picked line {pick or '?'} (checker unsure: compare lines together)")
        return m["loc_low"].format(p=p, q=max(1, p - 1)) if p > 1 else m["loc_low"].format(p=2, q=1)
    if pick == n:
        state["self_located"] = True
        _event(state, f"picked line {pick}: right line, found it themselves")
        return f"{m['loc_found'].format(n=n, lead=_lead(state, 'loc_found'))} {diag['ladder']['L1_point']}"
    state["self_located"] = False
    if pick is not None and pick < n:
        ok = diag["checks"][pick - 1].status == "ok"
        _event(state, f"picked line {pick}: before the error ({'proved correct' if ok else 'unchecked'})")
        text = m["loc_before" if ok else "loc_before_unsure"].format(p=pick, n=n)
        return f"{text} {diag['ladder']['L1_point']}"
    state["level"] = max(state["level"], 1)
    _event(state, f"picked line {pick}: after the error" if pick else "had no idea which line")
    text = m["loc_after"].format(p=pick, n=n) if pick else m["loc_none"].format(n=n)
    return f"{text} {diag['ladder']['L2_check']}"


def record_explanation(state: dict, text: str, lang: str) -> str:
    """Explain-back for a student who needed support: putting the trap in their own words is
    what makes it stick. Saved to their notebook, not graded (no API call, no judgement)."""
    state["explanation"] = text.strip()
    state["awaiting_explain"] = False
    _event(state, "explained the trap in their own words")
    return MSG[lang]["explained"]


def _success(state: dict, lang: str) -> dict:
    state["solved"] = True
    quick = (state.get("self_located") is not False and state["wrong_fixes"] == 0
             and state["confused"] == 0 and state["level"] <= 1)
    state["profile"] = "quick" if quick else "needed support"
    _event(state, "reached the final answer ✓")
    d, m = state["diag"], MSG[lang]
    if quick:
        reply = m["solved_quick"].format(praise=d.get("praise_specific", ""), challenge=d.get("challenge", ""),
                                         lead=_lead(state, "solved_quick"))
    else:
        reply = m["solved_support"].format(praise=d.get("praise_specific", ""), trap=d.get("misconception", ""),
                                           lead=_lead(state, "solved_support"))
        reply += m["explain"].format(n=d["first_error_line"])
        state["awaiting_explain"] = True
    return {"reply": reply, "level": "solved", "solved": True}


def new_state(question: str, lines: list[dict], ref: dict, diag: dict) -> dict:
    return {"question": question, "lines": lines, "ref": ref, "diag": diag,
            "level": 0, "wrong_fixes": 0, "confused": 0, "leaks_blocked": 0,
            "phase": "fix",                       # fix the wrong line -> "final": reach the answer
            "already": list(diag.get("student_values", [])),
            "missing": list(diag.get("missing", [])),
            "fixed_line": "", "events": [], "solved": False, "messages": [],
            "self_located": None, "picked": None,  # set by self_locate()
            "awaiting_explain": False, "explanation": ""}


def debug_json(obj) -> str:
    return json.dumps(obj, default=lambda o: o.__dict__ if hasattr(o, "__dict__") else str(o),
                      indent=2, ensure_ascii=False)
