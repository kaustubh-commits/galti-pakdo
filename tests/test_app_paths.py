"""The real Streamlit app, every self-locate path, start to finish (offline, from the cache).

Regression test for: after tapping a WRONG line, the student must still see the red box,
the tutor's message and the chat input, and be able to go on to a SymPy-verified final
answer, then the ending (recap -> explain-back or bonus -> saved -> next question).
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tutor import llm, media

APP = str(Path(__file__).resolve().parent.parent / "app.py")
CASES = {  # sample, language, read, confirm, fix, final
    "riya": ("riya_ap.jpg", "English", "Read my work", "Yes, this is what I wrote", "a20 = a + 19d", "a20 = 98"),
    "aman": ("aman_quadratic.jpg", "Hinglish", "Mera kaam padho", "Haan, maine yahi likha hai", "2x(x-3) = 0", "x = 0, 3"),
}
PICKS = {"riya": {"correct": "pick2", "earlier": "pick1", "later": "pick4", "none": "pick_none"},
         "aman": {"correct": "pick2", "earlier": "pick1", "later": "pick3", "none": "pick_none"}}


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "DEMO_MODE", True)            # never call the API from a test
    monkeypatch.setattr(media, "MEMORY_FILE", tmp_path / "memory.json")


def to_tutor(who, outcome):
    sample, lang, read, confirm, *_ = CASES[who]
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio(key="lang").set_value(lang).run()
    at.selectbox[0].select(sample).run()
    next(b for b in at.button if b.label == read).click().run()
    next(b for b in at.button if b.label == confirm).click().run()
    assert at.session_state["stage"] == "locate"
    at.button(key=PICKS[who][outcome]).click().run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("who", ["riya", "aman"])
@pytest.mark.parametrize("outcome", ["correct", "earlier", "later", "none"])
def test_every_path_reaches_a_verified_answer_and_a_clean_ending(who, outcome):
    at = to_tutor(who, outcome)
    S = at.session_state["state"]
    # the red box, the tutor's message and the chat input are all there
    assert at.session_state["stage"] == "tutor" and len(at.get("image")) >= 1
    assert S["messages"] and S["messages"][0]["role"] == "tutor"
    assert [c.key for c in at.chat_input] == ["chat_main"]
    *_, fix, final = CASES[who]
    at.chat_input(key="chat_main").set_value(fix).run()
    at.chat_input(key="chat_main").set_value(final).run()
    S = at.session_state["state"]
    assert S["solved"] and not at.exception                  # SymPy accepted the final answer
    E = S["end"]
    assert E["kind"] == ("explain" if outcome == "correct" else "bonus")
    assert not media.load_memory(at.session_state["student"])   # not saved before the ending
    if E["kind"] == "explain":
        at.chat_input(key="chat_learned").set_value("divide karne se pehle check karo").run()
    else:
        b = E["bonus"]
        at.chat_input(key="chat_bonus").set_value(", ".join(b["answers"])).run()
        assert at.session_state["state"]["end"]["result"] == "right"
    log = media.load_memory(at.session_state["student"])
    assert len(log) == 1 and log[0]["line"] == 2 and log[0]["question"]
    assert log[0]["self_located"] is (outcome == "correct")      # "No idea" = did not find it themselves
    at.button(key="next_q").click().run()
    assert at.session_state["stage"] == "upload"


@pytest.mark.parametrize("answers, result", [
    (["7", "8"], "saw the method"),                         # wrong twice: one hint, then the method
    (["7", None], "right after hint"),                      # wrong, then right
])
def test_bonus_wrong_answers_get_one_hint_then_the_method(answers, result):
    at = to_tutor("aman", "none")
    for m in ("2x(x-3) = 0", "x = 0, 3"):
        at.chat_input(key="chat_main").set_value(m).run()
    b = at.session_state["state"]["end"]["bonus"]
    for a in answers:
        at.chat_input(key="chat_bonus").set_value(a or ", ".join(b["answers"])).run()
    E = at.session_state["state"]["end"]
    assert E["result"] == result and E["step"] == "saved"
    if result == "saw the method":
        assert b["steps"][-1] in E["log"][-1][1]
    assert media.load_memory("Riya")[0]["bonus"] == result     # default name in the sidebar
