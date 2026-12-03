"""Hands-on test fixes: no raw errors, bare numbers aren't fixes, a clear next step,
language before upload, plain words in the teacher view. Offline; the model is stubbed."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tutor import llm, media
from tutor import pipeline as p

RIYA_REF = {"target": "a20", "answers": ["98"], "givens": {"a": "3", "d": "5", "n": "20"}, "question_sympy": ""}
RIYA_LINES = [{"text": "a = 3, d = 5", "sympy": "a = 3, d = 5"}, {"text": "a20 = a + 20d", "sympy": "a20 = a + 20*d"},
              {"text": "a20 = 3 + 20 x 5", "sympy": "a20 = 3 + 20*5"}, {"text": "a20 = 103", "sympy": "a20 = 103"}]
AMAN_REF = {"target": "x", "answers": ["0", "3"], "givens": {}, "question_sympy": "2*x**2 = 6*x"}
AMAN_LINES = [{"text": "2x^2 = 6x", "sympy": "2*x**2 = 6*x"}, {"text": "2x = 6 (divide by x)", "sympy": "2*x = 6"},
              {"text": "x = 3", "sympy": "x = 3"}]


def boom(*_a, **_k):
    raise llm.LLMError("DEMO_MODE is on and this request is not cached.")


def make_state(monkeypatch, ref, lines, question):
    monkeypatch.setattr(p, "ask_json", lambda *_a, **_k: {
        "first_error_line": 2, "misconception": "m", "teacher_note": "", "ladder": {k: f"hint {k}" for k in p.LEVELS},
        "praise_specific": "Good start.", "challenge": "Another one."})
    d = p.diagnose(question, lines, ref, "English")
    monkeypatch.setattr(p, "ask_json", boom)              # from here on the model is unreachable
    return p.new_state(question, lines, ref, d)


@pytest.fixture
def riya(monkeypatch):
    return make_state(monkeypatch, RIYA_REF, RIYA_LINES, "Find the 20th term of AP 3, 8, 13")


@pytest.fixture
def aman(monkeypatch):
    return make_state(monkeypatch, AMAN_REF, AMAN_LINES, "Solve 2x^2 = 6x")


# ---------------------------------------------------------------- 1. never a raw error
def test_model_failure_falls_back_to_the_hint_and_logs_the_error(aman):
    out = p.tutor_turn(aman, "hmm", "English")
    assert out["reply"] == "hint L1_point" and not out["solved"]
    assert "LLMError" in aman["errors"][0] and "LLMError" not in out["reply"] and "cached" not in out["reply"]


def test_wrong_line_offline_gets_kind_feedback_without_the_answer(aman):
    out = p.tutor_turn(aman, "x = 3", "English")                       # same old answer: wrong
    assert out["reply"].startswith(p.MSG["English"]["fb_wrong"])
    assert not p.leaks_answer(out["reply"], AMAN_REF, ["0"]) and "loses" not in out["reply"]


def test_confused_offline_still_gets_deeper_help(aman):
    out = p.tutor_turn(aman, "samajh nahi aaya", "Hinglish")
    assert aman["level"] == 1 and "hint L2_check" in out["reply"]


# ---------------------------------------------------------------- 2. bare numbers answer the question
@pytest.mark.parametrize("msg", ["19", "21", "98"])
def test_bare_number_is_an_answer_not_a_fix(riya, msg):
    out = p.tutor_turn(riya, msg, "English")
    assert not out["solved"] and riya["wrong_fixes"] == 0 and riya["level"] == 0
    assert out["reply"] == "Good thinking. Now write the whole corrected line, starting with a20 = ..."


def test_model_cannot_turn_a_bare_number_into_a_fix(riya, monkeypatch):
    monkeypatch.setattr(p, "ask_json", lambda *_a, **_k: {"intent": "attempt", "proposed_fix": "a20 = 98", "reply": "Ok?"})
    assert not p.tutor_turn(riya, "98", "English")["solved"]


def test_full_lines_are_still_fixes(riya):
    assert p.tutor_turn(riya, "a20 = a + 19d", "English")["reply"].startswith("Yes, that line is right")
    assert p.tutor_turn(riya, "a20 = 98", "English")["solved"]


def test_bare_number_in_the_final_phase_asks_for_a_full_line(riya):
    p.tutor_turn(riya, "a20 = a + 19d", "English")
    out = p.tutor_turn(riya, "98", "Hinglish")
    assert not out["solved"] and "a20 = ..." in out["reply"]


# ---------------------------------------------------------------- 3. quick replies
def test_hint_button_needs_no_model_and_goes_one_level_deeper(aman):
    out = p.ask_hint(aman)
    assert aman["level"] == 1 and out["reply"] == "hint L2_check"
    assert "asked for a hint" in aman["events"][-1]


# ---------------------------------------------------------------- 4. language mid-question
def test_language_change_keeps_hints_when_the_model_is_unreachable(aman):
    before = dict(aman["diag"]["ladder"])
    assert p.relanguage(aman, "Hinglish") is False
    assert aman["diag"]["ladder"] == before and aman["errors"]


def test_language_change_rediagnoses_when_possible(aman, monkeypatch):
    monkeypatch.setattr(p, "ask_json", lambda *_a, **_k: {
        "first_error_line": 2, "misconception": "m", "teacher_note": "",
        "ladder": {k: f"Hinglish {k}" for k in p.LEVELS}, "praise_specific": "", "challenge": ""})
    assert p.relanguage(aman, "Hinglish") is True
    assert aman["diag"]["ladder"]["L1_point"] == "Hinglish L1_point" and aman["diag"]["first_error_line"] == 2


# ---------------------------------------------------------------- 5. plain words
def test_later_line_message_is_plain():
    assert p.MSG["English"]["loc_after"].format(p=3, n=2) == \
        "Close! Line 3 is wrong only because line 2 went wrong first. Look at the red box."


def test_trail_reads_like_a_sentence(aman):
    p.self_locate(aman, 3, "English")
    assert aman["events"][0] == "picked line 3 → the mistake is actually on line 2 → started with more help → help level 2 of 5"


# ---------------------------------------------------------------- the app itself (offline)
APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "DEMO_MODE", True)
    monkeypatch.setattr(media, "MEMORY_FILE", tmp_path / "memory.json")
    return AppTest.from_file(APP, default_timeout=60)


def to_tutor(at, sample, lang, read, confirm, pick):
    at.run()
    at.radio(key="lang").set_value(lang).run()               # chosen on the upload screen
    at.selectbox[0].select(sample).run()
    next(b for b in at.button if b.label == read).click().run()
    next(b for b in at.button if b.label == confirm).click().run()
    at.button(key=pick).click().run()
    return at


def text_of(at):
    return " ".join(str(m.value) for m in at.markdown) + " ".join(str(c.value) for c in at.caption)


def test_unreadable_photo_shows_a_kind_message(app, monkeypatch):
    from tutor import pipeline
    monkeypatch.setattr(pipeline, "transcribe", boom)
    app.run()
    app.selectbox[0].select("riya_ap.jpg").run()
    next(b for b in app.button if b.label == "Read my work").click().run()
    assert not app.exception
    assert app.warning[0].value.startswith("I couldn't read this page right now")
    assert "LLMError" not in app.warning[0].value


def test_next_step_box_and_quick_replies(app):
    at = to_tutor(app, "riya_ap.jpg", "English", "Read my work", "Yes, this is what I wrote", "pick2")
    page = text_of(at)
    assert "Rewrite line 2 correctly" in page and "a20 = a + _ × d" in page and "98" not in page.split("Your next step")[1][:200]
    at.button(key="qr_hint").click().run()                   # offline, no model call
    assert at.session_state["state"]["level"] == 1 and not at.exception
    at.button(key="qr_confused").click().run()               # not cached in demo mode: fallback, no raw error
    last = at.session_state["state"]["messages"][-1]["content"]
    assert "Error" not in last and "cached" not in last and at.session_state["state"]["errors"]
    at.chat_input(key="chat_main").set_value("a20 = a + 19d").run()
    assert "a20 = ?" in text_of(at)                          # final phase template


def test_language_change_mid_question_in_demo_mode(app):
    at = to_tutor(app, "aman_quadratic.jpg", "Hinglish", "Mera kaam padho", "Haan, maine yahi likha hai", "pick2")
    ladder = dict(at.session_state["state"]["diag"]["ladder"])
    at.radio(key="lang").set_value("English").run()
    assert any("Language will apply from the next question." in i.value for i in at.info)
    assert at.session_state["state"]["diag"]["ladder"] == ladder and not at.exception


def test_teacher_view_is_plain(app):
    at = to_tutor(app, "riya_ap.jpg", "English", "Read my work", "Yes, this is what I wrote", "pick3")
    page = text_of(at)
    assert "How the tutor decided" in [e.label for e in at.expander]
    assert "Correct answer:" in page and "Mistake is on:" in page and "(very sure)" in page
    assert "Help level:" in page and "of 5" in page
    assert "picked line 3 → the mistake is actually on line 2 → started with more help" in page
    assert "pitch" not in page                               # technical details stay behind the toggle
