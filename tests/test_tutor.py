"""Tutor-flow tests: leak guard, diagnosis rules and the fix -> final-answer flow.

The LLM is replaced by a stub, so these run offline and cost no quota.
"""
import re as _re

import pytest

from tutor import pipeline as p

AMAN_REF = {"target": "x", "answers": ["0", "3"], "givens": {}, "question_sympy": "2*x**2 = 6*x"}
RIYA_REF = {"target": "a20", "answers": ["98"], "givens": {"a": "3", "d": "5", "n": "20"}}


# ---------------------------------------------------------------- leak guard
@pytest.mark.parametrize("reply", [
    "Zara x = 0 ko original equation mein put karke check karo.",      # Aman's model-written L2
    "3x(x - 3) = 0 se x = 0 aur x = 3 milta hai.",                      # 'different numbers', same roots
    "Try writing 2x(x-3) = 0.",                                          # the corrected line itself
    "The answer is 3.",
])
def test_leak_guard_blocks_aman_leaks(reply):
    assert p.leaks_answer(reply, AMAN_REF, missing=["0"])


@pytest.mark.parametrize("reply", [
    "Line 2 mein aapne dono sides x se divide kiya, kya yeh safe hai?",
    "Agar x^2 = 5x ho, toh x ki kitni values aani chahiye?",            # parallel problem, different roots
    "Your line says x = 3. Is that the only value that works?",          # x = 3 is the student's own value
])
def test_leak_guard_allows_real_hints(reply):
    assert not p.leaks_answer(reply, AMAN_REF, missing=["0"])


def test_leak_guard_blocks_single_final_value():
    assert p.leaks_answer("So the 20th term is 98.", RIYA_REF, missing=["98"])
    assert not p.leaks_answer("To find the 5th term we use a + 4d = 18.", RIYA_REF, missing=["98"])


# ---------------------------------------------------------------- diagnosis
def _fake_diag(monkeypatch, ladder, chosen=2):
    monkeypatch.setattr(p, "ask_json", lambda *a, **k: {
        "first_error_line": chosen, "misconception": "divided by x", "teacher_note": "",
        "ladder": dict(ladder), "praise_specific": "Good start.", "challenge": "Solve 3x^2 = 12x."})


AMAN_LINES = [{"text": "2x^2 = 6x", "sympy": "2*x**2 = 6*x"},
              {"text": "2x = 6 (divide by x)", "sympy": "2*x = 6"},
              {"text": "x = 3", "sympy": "x = 3"}]


def test_diagnose_screens_leaky_hints(monkeypatch):
    ladder = {k: "Look again at line 2. What did you do?" for k in p.LEVELS}
    ladder["L2_check"] = "Put x = 0 into the original equation."
    _fake_diag(monkeypatch, ladder)
    d = p.diagnose("Solve 2x^2 = 6x", AMAN_LINES, AMAN_REF, "English")
    assert d["first_error_line"] == 2 and d["confidence"] == "high"
    assert d["ladder_replaced"] == ["L2_check"]
    assert d["ladder"]["L2_check"] == p.SAFE_LADDER["English"]["L2_check"]
    assert d["student_values"] == ["3"] and d["missing"] == ["0"]


def test_diagnose_never_accepts_a_line_sympy_proved_correct(monkeypatch):
    _fake_diag(monkeypatch, {k: "hint" for k in p.LEVELS}, chosen=1)   # LLM blames correct line 1
    d = p.diagnose("Solve 2x^2 = 6x", AMAN_LINES, AMAN_REF, "English")
    assert d["first_error_line"] == 2


def test_right_final_answer_with_unreadable_middle_line_is_not_blamed(monkeypatch):
    monkeypatch.setattr(p, "ask_json", lambda *a, **k: pytest.fail("should not ask the LLM to blame a line"))
    lines = [{"text": "x^2 - 5x + 6 = 0", "sympy": "x**2 - 5*x + 6 = 0"},
             {"text": "factorise kiya", "sympy": "factorise kiya"},
             {"text": "x = 2, 3", "sympy": "x = 2, 3"}]
    d = p.diagnose("Solve x^2 - 5x + 6 = 0", lines, {"target": "x", "answers": ["2", "3"], "givens": {}}, "English")
    assert d["all_correct"]


# ---------------------------------------------------------------- tutoring flow
def _aman_state(monkeypatch):
    _fake_diag(monkeypatch, {k: f"hint {k}" for k in p.LEVELS})
    d = p.diagnose("Solve 2x^2 = 6x", AMAN_LINES, AMAN_REF, "Hinglish")
    return p.new_state("Solve 2x^2 = 6x", AMAN_LINES, AMAN_REF, d)


def test_fixing_the_line_then_reaching_the_answer(monkeypatch):
    s = _aman_state(monkeypatch)
    out = p.tutor_turn(s, "2x^2 - 6x = 0", "Hinglish")               # decided by SymPy, no LLM
    assert not out["solved"] and s["phase"] == "final"
    out = p.tutor_turn(s, "x = 0, 3", "Hinglish")
    assert out["solved"] and s["profile"] == "quick"


def test_lost_root_is_progress_and_does_not_escalate(monkeypatch):
    s = _aman_state(monkeypatch)
    out = p.tutor_turn(s, "x = 0 bhi ho sakta hai?", "Hinglish")
    assert out["reply"].split("!")[0] + "!" in p.LEADS["progress"] and s["level"] == 0 and s["wrong_fixes"] == 0
    assert s["missing"] == []


def test_confused_student_gets_deeper_help(monkeypatch):
    s = _aman_state(monkeypatch)
    monkeypatch.setattr(p, "ask_json", lambda *a, **k: {"intent": "confused", "proposed_fix": "", "reply": "Socho."})
    p.tutor_turn(s, "samajh nahi aaya", "Hinglish")
    p.tutor_turn(s, "x = 3", "Hinglish")                               # repeats the old answer: wrong
    assert s["level"] == 2 and s["confused"] == 1 and s["wrong_fixes"] == 1
    out = p.tutor_turn(s, "2x(x-3) = 0", "Hinglish")
    out = p.tutor_turn(s, "x = 0, 3", "Hinglish")
    assert out["solved"] and s["profile"] == "needed support"
    assert any("samajh nahi aaya" in e for e in s["events"])


def test_tutor_reply_that_leaks_is_replaced(monkeypatch):
    s = _aman_state(monkeypatch)
    monkeypatch.setattr(p, "ask_json", lambda *a, **k: {"intent": "other", "proposed_fix": "", "reply": "Check x = 0!"})
    out = p.tutor_turn(s, "hmm", "Hinglish")
    assert "x = 0" not in out["reply"] and s["leaks_blocked"] == 1


# ---------------------------------------------------------------- self-locate ("Pehle khud pakdo")
def test_picking_the_right_line_is_a_light_touch(monkeypatch):
    s = _aman_state(monkeypatch)
    msg = p.self_locate(s, 2, "Hinglish")
    assert any(msg.startswith(lead) for lead in p.LEADS["loc_found"])
    assert s["self_located"] is True and s["level"] == 0


def test_picking_a_correct_earlier_line_says_it_is_correct(monkeypatch):
    s = _aman_state(monkeypatch)
    msg = p.self_locate(s, 1, "English")
    assert "Line 1 is actually correct" in msg and s["level"] == 0 and s["self_located"] is False


def test_picking_a_later_line_or_no_idea_starts_deeper(monkeypatch):
    for pick in (3, None):
        s = _aman_state(monkeypatch)
        p.self_locate(s, pick, "English")
        assert s["level"] == 1 and s["self_located"] is False


def test_wrong_pick_means_not_quick_and_asks_to_explain(monkeypatch):
    s = _aman_state(monkeypatch)
    p.self_locate(s, None, "Hinglish")
    p.tutor_turn(s, "2x(x-3) = 0", "Hinglish")
    out = p.tutor_turn(s, "x = 0, 3", "Hinglish")
    assert out["solved"] and s["profile"] == "needed support"
    from tutor import ending
    assert ending.activity(s) == "bonus"                     # a wrong pick ends with a bonus question
    assert "notebook" in p.record_explanation(s, "x se divide karne se x = 0 kho gaya", "Hinglish")


def test_quick_student_is_not_asked_to_explain(monkeypatch):
    s = _aman_state(monkeypatch)
    p.self_locate(s, 2, "English")
    p.tutor_turn(s, "2x(x-3) = 0", "English")
    out = p.tutor_turn(s, "x = 0, 3", "English")
    assert s["profile"] == "quick" and not s["awaiting_explain"] and "Try this one next" in out["reply"]



# ---------------------------------------------------------------- tutor voice (fixed messages)

EMOJI = _re.compile("[\U0001F300-\U0001FAFF☀-➿✅✔✓]")


@pytest.mark.parametrize("lang", ["English", "हिंदी"])
def test_english_and_hindi_messages_are_plain(lang):
    for key, text in p.MSG[lang].items():
        assert not EMOJI.search(text), (lang, key)
        assert "!" not in text or key == "loc_after", (lang, key)   # "Close! ..." is the one deliberate one
        assert "{lead}" not in text, (lang, key)


def test_hinglish_messages_have_no_emoji():
    for key, text in p.MSG["Hinglish"].items():
        assert not EMOJI.search(text), key
    for moment, lines in p.LEADS.items():
        assert 2 <= len(lines) <= 3 and not any(EMOJI.search(x) for x in lines), moment


def test_lead_rotation_is_seeded_so_a_replay_is_identical():
    st = {"question": "Solve 2x^2 = 6x", "messages": [1, 2, 3]}
    assert len({p._lead(st, "solved_quick") for _ in range(20)}) == 1
    picks = {p._lead({"question": f"q{i}", "messages": []}, "solved_quick") for i in range(30)}
    assert len(picks) > 1                       # different questions do rotate


def test_wrong_attempt_gets_warmth_in_hinglish_and_no_meme(monkeypatch):
    s = _aman_state(monkeypatch)
    monkeypatch.setattr(p, "ask_json", lambda *a, **k: {"intent": "other", "proposed_fix": "", "reply": "Socho."})
    out = p.tutor_turn(s, "x = 3", "Hinglish")
    assert out["reply"].startswith(tuple(p.LEADS["warm"]))
    joking = [x for m in ("loc_found", "progress", "solved_quick", "solved_support") for x in p.LEADS[m]]
    assert not any(j in out["reply"] for j in joking)


def test_no_warm_prefix_in_english_or_on_ordinary_turns(monkeypatch):
    s = _aman_state(monkeypatch)
    monkeypatch.setattr(p, "ask_json", lambda *a, **k: {"intent": "other", "proposed_fix": "", "reply": "Socho."})
    assert p.tutor_turn(s, "x = 3", "English")["reply"] == "Socho."
    assert p.tutor_turn(s, "hmm", "Hinglish")["reply"] == "Socho."
