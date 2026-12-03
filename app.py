"""Galti Pakdo - an AI maths tutor that points at the line where your thinking broke.

Run:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from tutor import llm, pipeline, verify
from tutor.media import draw_boxes, load_memory, load_photo, remember, speak

st.set_page_config(page_title="Galti Pakdo · Seekho maths tutor", page_icon="🔍", layout="wide")
SAMPLES = Path(__file__).parent / "samples"
UI = {
    "English": {"label": "Check this line", "confirm": "Is this exactly what you wrote? Fix any line we misread.",
                "start": "Look at the red box on your page."},
    "Hinglish": {"label": "Yeh line dekho", "confirm": "Kya aapne exactly yahi likha tha? Agar kuch galat padha ho toh theek karo.",
                 "start": "Apne page pe red box dekho."},
    "हिंदी": {"label": "Check this line", "confirm": "क्या आपने यही लिखा था? जो लाइन गलत पढ़ी गई हो उसे ठीक करें।",
              "start": "अपने पेज पर लाल बॉक्स देखिए।"},
}
ss = st.session_state
ss.setdefault("stage", "upload")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🔍 Galti Pakdo")
    st.caption("Find where your thinking broke, then fix it yourself.")
    student = st.text_input("Student name", value=ss.get("student", "Riya"), key="student")
    lang = st.radio("Language", list(UI), horizontal=True, key="lang")
    voice = st.toggle("🔊 Read replies aloud", value=False)
    st.caption(f"Model: `{llm.PROVIDER} / {llm.MODELS[llm.PROVIDER]}`" + (" · DEMO_MODE" if llm.DEMO_MODE else ""))

    past = load_memory(student)
    if past:
        st.subheader("📒 Past mistakes")
        for p in past[-5:]:
            st.write(f"- {p['misconception']} ({'fixed' if p['fixed_by_self'] else 'not yet'}, {p['hints_used']} hints)")

    if st.button("↺ New question", use_container_width=True):
        for k in ["stage", "img", "jpeg", "tx", "state", "ref"]:
            ss.pop(k, None)
        st.rerun()

st.header("Upload your question and your attempt")

# ---------------------------------------------------------------- 1. upload + transcribe
if ss.stage == "upload":
    c1, c2 = st.columns([2, 1])
    with c1:
        up = st.file_uploader("Photo of your notebook (question + your working)", type=["jpg", "jpeg", "png", "heic", "webp"])
    with c2:
        samples = sorted(p.name for p in SAMPLES.glob("*.jp*g")) if SAMPLES.exists() else []
        pick = st.selectbox("…or try a sample", ["—"] + samples)
    raw = up.getvalue() if up else (SAMPLES / pick).read_bytes() if pick != "—" else None
    if raw:
        img, jpeg = load_photo(raw)
        st.image(img, width=420)
        if st.button("📖 Read my work", type="primary"):
            with st.spinner("Reading your handwriting exactly as written…"):
                try:
                    ss.tx = pipeline.transcribe(jpeg)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not read the photo: {e}")
                    st.stop()
            ss.img, ss.jpeg, ss.stage = img, jpeg, "confirm"
            st.rerun()

# ---------------------------------------------------------------- 2. student confirms transcription
elif ss.stage == "confirm":
    st.info("**Step 2 · " + UI[lang]["confirm"] + "**  \nAI readers often 'fix' mistakes while reading. "
            "We show you exactly what we read, so we check *your* thinking, not a corrected copy.")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.image(draw_boxes(ss.img, ss.tx["lines"]), use_container_width=True)
    with c2:
        q = st.text_area("Question", ss.tx.get("question", ""), height=80)
        df = pd.DataFrame([{"line": ln["line_no"], "you wrote": ln["text"], "maths": ln["sympy"]} for ln in ss.tx["lines"]])
        edited = st.data_editor(df, num_rows="dynamic", use_container_width=True, hide_index=True,
                                column_config={"line": st.column_config.NumberColumn(disabled=True),
                                               "maths": st.column_config.TextColumn(help="Machine-readable form used by the checker")})
        if st.button("✅ Yes, this is what I wrote, check it", type="primary"):
            orig = {ln["line_no"]: ln for ln in ss.tx["lines"]}
            lines = []
            for i, r in enumerate(edited.to_dict("records"), start=1):
                # match boxes by the ORIGINAL line number, not the row position, so deleting
                # or adding a row doesn't shift every red box onto the wrong line
                src = orig.get(int(r["line"])) if pd.notna(r.get("line")) else None
                text = str(r["you wrote"]) if pd.notna(r["you wrote"]) else ""
                maths = str(r["maths"]) if pd.notna(r["maths"]) else ""
                if src is None or (text != src.get("text") and maths == src.get("sympy")):
                    maths = verify.checkable("", text)   # student fixed a misread: re-derive the maths
                lines.append({"line_no": i, "text": text, "sympy": maths or text,
                              "box_2d": src.get("box_2d") if src else None})
            with st.spinner("Solving it myself, then checking every line of yours with SymPy…"):
                try:
                    ref = pipeline.solve(q)
                    diag = pipeline.diagnose(q, lines, ref, lang)
                except Exception as e:  # noqa: BLE001
                    st.error(f"Checking failed: {e}")
                    st.stop()
            ss.state = pipeline.new_state(q, lines, ref, diag)
            if not diag["all_correct"]:
                ladder = diag["ladder"]
                opening = UI[lang]["start"] + " " + ladder["L1_point"]
                if diag["confidence"] == "low":  # not sure: let the student hunt for it
                    opening = ("I think something changes around here. Can you check this line against the one "
                               "before it, step by step? " + ladder["L1_point"])
                ss.state["messages"].append({"role": "tutor", "content": opening})
            ss.stage = "tutor"
            st.rerun()

# ---------------------------------------------------------------- 3. tutoring
elif ss.stage == "tutor":
    S = ss.state
    diag = S["diag"]
    c1, c2 = st.columns([1, 1.1])
    with c1:
        if diag["all_correct"]:
            st.image(ss.img, width="stretch")
        elif diag["confidence"] == "low":   # SymPy proved nothing wrong: never point a red box
            st.image(draw_boxes(ss.img, S["lines"]), width="stretch")
        else:
            st.image(draw_boxes(ss.img, S["lines"], diag["first_error_line"], UI[lang]["label"]), width="stretch")
        with st.expander("👩‍🏫 Teacher view (how the AI decided)"):
            st.write(f"**Reference answer(s):** {', '.join(S['ref']['answers'])} "
                     f"({'verified by SymPy' if S['ref'].get('verified_by_sympy') else 'from LLM, not symbolically verified'})")
            st.dataframe(pd.DataFrame([{"line": c.line_no, "student wrote": c.text, "SymPy": c.status, "why": c.detail}
                                       for c in diag["checks"]]), hide_index=True, use_container_width=True)
            if not diag["all_correct"]:
                st.write(f"**First error:** line {diag['first_error_line']} · confidence **{diag['confidence']}**")
                st.write(f"**Misconception:** {diag.get('misconception','')} ({diag.get('error_type','')})")
                st.write(f"**Note:** {diag.get('teacher_note','')}")
                st.write(f"**Hint level:** {pipeline.LEVELS[S['level']]} · phase: {S['phase']} · wrong fixes: "
                         f"{S['wrong_fixes']} · confused signals: {S['confused']} · answer leaks blocked: {S['leaks_blocked']}")
                if diag.get("ladder_replaced"):
                    st.write(f"**Hints replaced by the leak guard:** {', '.join(diag['ladder_replaced'])}")
                if S["events"]:
                    st.write("**Adaptation trail:**")
                    st.markdown("\n".join(f"{i}. {e}" for i, e in enumerate(S["events"], 1)))
            st.caption(f"Boxes: {ss.tx.get('box_note', 'model boxes')}")
    with c2:
        if diag["all_correct"]:
            st.success("Every line checks out. Well done! 🎉")
        for i, m in enumerate(S["messages"]):
            with st.chat_message("assistant" if m["role"] == "tutor" else "user", avatar="🧑‍🏫" if m["role"] == "tutor" else "🧒"):
                st.markdown(m["content"])
                if voice and m["role"] == "tutor" and i == len(S["messages"]) - 1:
                    audio = speak(m["content"], lang)
                    if audio:
                        st.audio(audio, format="audio/mp3", autoplay=True)
        if S["solved"]:
            if S.get("_celebrate", True):
                st.balloons()
                S["_celebrate"] = False
            st.caption(f"Student profile this time: **{S.get('profile')}**")
        elif not diag["all_correct"]:
            msg = st.chat_input("Reply, ask, or type your corrected line" if S["phase"] == "fix"
                                else "Carry on: type your next line or your final answer")
            if msg:
                S["messages"].append({"role": "student", "content": msg})
                with st.spinner("Thinking…"):
                    try:
                        out = pipeline.tutor_turn(S, msg, lang)
                    except Exception as e:  # noqa: BLE001
                        out = {"reply": f"(Error talking to the model: {e})", "solved": False}
                S["messages"].append({"role": "tutor", "content": out["reply"]})
                if out.get("solved"):
                    remember(student, diag.get("misconception", ""), True, S["level"] + 1)
                st.rerun()
