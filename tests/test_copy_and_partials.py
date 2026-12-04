"""Partial final answers are progress, not mistakes; Meri Copy is a revision notebook.
Offline: the model is stubbed or replayed from the cache."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tutor import ending, llm, media
from tutor import pipeline as p

from .test_fixes import AMAN_LINES, AMAN_REF, RIYA_LINES, RIYA_REF, make_state


def calls(monkeypatch):
    """Count model calls; the model is unreachable (falls back to code)."""
    n = []

    def boom(*_a, **_k):
        n.append(1)
        raise llm.LLMError("unreachable")
    monkeypatch.setattr(p, "ask_json", boom)
    return n


@pytest.fixture
def aman_final(monkeypatch):
    S = make_state(monkeypatch, AMAN_REF, AMAN_LINES, "Solve 2x^2 = 6x")
    assert p.tutor_turn(S, "2x(x-3) = 0", "Hinglish")["reply"].startswith("Haan, ab yeh line sahi hai")
    assert S["phase"] == "final" and S["fixed_line"] == "2x(x-3) = 0"
    return S


# ---------------------------------------------------------------- 1. partial final answers
@pytest.mark.parametrize("ans, found", [("x = 3", "x = 3"), ("x = 0", "x = 0")])
def test_a_subset_of_the_roots_is_half_done(aman_final, monkeypatch, ans, found):
    n, level = calls(monkeypatch), aman_final["level"]
    out = p.tutor_turn(aman_final, ans, "Hinglish")
    assert out["reply"] == f"Aadha kaam ho gaya! {found} sahi hai. Ek root aur hai, dhoondho?"
    assert not out["solved"] and aman_final["level"] == level and not n          # no new hint, no model call
    assert aman_final["wrong_fixes"] == 0 and aman_final["final_wrong"] == 0


@pytest.mark.parametrize("lang, start", [("English", "Half done. x = 3 is right."), ("हिंदी", "आधा काम हो गया।")])
def test_half_done_in_every_language(aman_final, lang, start):
    assert p.tutor_turn(aman_final, "x = 3", lang)["reply"].startswith(start)


def test_wrong_final_answers_escalate_only_from_the_second_one_level_at_a_time(aman_final):
    level = aman_final["level"]
    p.tutor_turn(aman_final, "x = 5", "English")
    assert aman_final["level"] == level                                        # 1st wrong: patience
    p.tutor_turn(aman_final, "x = 7", "English")
    assert aman_final["level"] == level + 1                                    # 2nd: one level
    p.tutor_turn(aman_final, "x = 2", "English")
    assert aman_final["level"] == level + 2                                    # 3rd: one more, never a jump


def test_model_saying_confused_cannot_escalate_the_first_wrong_final(aman_final, monkeypatch):
    monkeypatch.setattr(p, "ask_json", lambda *_a, **_k: {"intent": "confused", "proposed_fix": "", "reply": "Hmm, dekho."})
    level = aman_final["level"]
    p.tutor_turn(aman_final, "x = 5", "Hinglish")
    assert aman_final["level"] == level


def test_partial_then_full_answer_solves_and_keeps_the_students_lines(aman_final):
    p.tutor_turn(aman_final, "x = 3", "Hinglish")
    assert p.tutor_turn(aman_final, "x = 0, 3", "Hinglish")["solved"]
    assert aman_final["fixed_line"] == "2x(x-3) = 0" and aman_final["final_answer"] == "x = 0, 3"


def test_fix_phase_is_unchanged_a_bare_old_root_still_loses_one(monkeypatch):
    S = make_state(monkeypatch, AMAN_REF, AMAN_LINES, "Solve 2x^2 = 6x")
    p.tutor_turn(S, "x = 3", "English")                                        # the line itself must be fixed first
    assert S["phase"] == "fix" and S["wrong_fixes"] == 1


def test_fixing_straight_to_the_answer_saves_it_as_the_corrected_line(monkeypatch):
    S = make_state(monkeypatch, RIYA_REF, RIYA_LINES, "Find the 20th term")
    assert p.tutor_turn(S, "a20 = 98", "English")["solved"]
    assert S["fixed_line"] == S["final_answer"] == "a20 = 98"


# ---------------------------------------------------------------- 2. Meri Copy as a revision notebook
def test_chapter_rules_come_from_templates():
    assert ending.rule(RIYA_REF, "English") == "a_n = a + (n − 1)d"
    assert "never divide by a variable" in ending.rule(AMAN_REF, "English").lower()
    assert ending.rule({"target": "x", "answers": ["2"], "givens": {}, "question_sympy": "x + 1 = 3"}, "English") == ""


def test_remember_keeps_the_notebook_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "MEMORY_FILE", tmp_path / "m.json")
    media.remember("Aman", "divided by x", True, 2, question="Solve 2x^2 = 6x", wrong_line="2x = 6",
                   fixed_line="2x(x-3) = 0", final_answer="x = 0, 3", rule="ab = 0")
    (e,) = media.load_memory("aman")
    assert (e["wrong_line"], e["fixed_line"], e["final_answer"], e["rule"]) == ("2x = 6", "2x(x-3) = 0", "x = 0, 3", "ab = 0")


APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_meri_copy_page_shows_one_notebook_card_per_question(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "DEMO_MODE", True)
    monkeypatch.setattr(media, "MEMORY_FILE", tmp_path / "memory.json")
    media.remember("Riya", "", True, 1, question="Q old", final_answer="x = 1")               # no mistake
    media.remember("Riya", "Divided by x, so x = 0 got lost", True, 3, question="Q new",
                   wrong_line="2x = 6", fixed_line="2x(x-3) = 0", final_answer="x = 0, 3",
                   rule=ending.rule(AMAN_REF, "Hinglish"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio(key="lang").set_value("Hinglish").run()
    at.sidebar.segmented_control[0].set_value("Meri Copy").run()
    assert not at.exception
    cards = [m.value for m in at.markdown if 'class="gp-card"' in m.value]
    assert len(cards) == 2 and "Q new" in cards[0] and "Q old" in cards[1]     # newest first
    new, old = cards
    assert "Meri galti:" in new and "<s>2x = 6</s>" in new and "Sahi line:" in new and "2x(x-3) = 0" in new
    assert "x = 0, 3" in new and "Yaad rakhna:" in new and "Agar ab = 0" in new
    assert "Pehli baar mein sahi ✓" in old and "Meri galti" not in old and "x = 1" in old
    assert not at.get("arrow_vega_lite_chart") and not at.get("vega_lite_chart")  # no hints chart
    page = " ".join(m.value for m in at.markdown if "<style>" not in m.value).lower()
    assert "hints" not in page and "help it took" not in page                    # no stats line


def test_finishing_a_session_saves_the_students_own_lines(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "DEMO_MODE", True)
    monkeypatch.setattr(media, "MEMORY_FILE", tmp_path / "memory.json")
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.selectbox[0].select("riya_ap.jpg").run()
    next(b for b in at.button if b.label == "Read my work").click().run()
    next(b for b in at.button if b.label == "Yes, this is what I wrote").click().run()
    at.button(key="pick2").click().run()
    for m in ("a20 = a + 19d", "a20 = 98"):
        at.chat_input(key="chat_main").set_value(m).run()
    at.chat_input(key="chat_learned").set_value("n-1 times d").run()
    (e,) = media.load_memory("Riya")
    assert e["fixed_line"] == "a20 = a + 19d" and e["final_answer"] == "a20 = 98"
    assert e["wrong_line"] and e["rule"] == "a_n = a + (n − 1)d"
