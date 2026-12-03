"""'Graph se dekho' and the Meri Copy log: offline tests, no API."""
import json

import pytest

from tutor import graphs, media

AMAN = {"ref": {"target": "x", "question_sympy": "2*x**2 = 6*x", "answers": ["0", "3"], "givens": {}},
        "diag": {"all_correct": False, "first_error_line": 2},
        "lines": [{"text": "2x^2 = 6x", "sympy": "2*x**2 = 6*x"}, {"text": "2x = 6 (divide by x)", "sympy": "2*x = 6"},
                  {"text": "x = 3", "sympy": "x = 3"}]}
RIYA = {"ref": {"target": "a20", "question_sympy": "", "answers": ["98"], "givens": {"a": "3", "d": "5", "n": "20"}},
        "diag": {"all_correct": False, "first_error_line": 2},
        "lines": [{"text": "a = 3, d = 5", "sympy": "a = 3, d = 5"}, {"text": "a20 = a + 20d", "sympy": "a20 = a + 20*d"}]}


def state(base, solved=False, **kw):
    return {**base, "solved": solved, "level": 0, "confused": 0, **kw}


def spec(g):
    return json.dumps(g["chart"].to_dict())


def marks(g):
    return [layer["mark"]["type"] if isinstance(layer["mark"], dict) else layer["mark"]
            for layer in g["chart"].to_dict()["layer"]]


# ---------------------------------------------------------------- equation: the leak guard
def test_unsolved_equation_graph_shows_no_numbers():
    g = graphs.for_state(state(AMAN), "English")
    assert g["kind"] == "equation"
    assert "text" not in marks(g)                              # no root labels
    for layer in g["chart"].to_dict()["layer"]:
        for ch in ("x", "y"):
            axis = layer.get("encoding", {}).get(ch, {}).get("axis")
            if axis is not None:
                assert axis["labels"] is False and axis["ticks"] is False
    rule = g["chart"].to_dict()["layer"][0]
    assert "x" not in rule["encoding"]                         # only the zero line, never a line at x = 0


def test_unsolved_caption_counts_crossings_without_giving_values():
    for lang, text in [("English", "twice"), ("Hinglish", "do baar"), ("हिंदी", "दो बार")]:
        cap = graphs.for_state(state(AMAN), lang)["caption"]
        assert text in cap and not any(ch.isdigit() for ch in cap), cap
    assert graphs.for_state(state(AMAN), "English")["caption"].endswith("Where did one go?")


def test_solved_equation_graph_labels_the_roots():
    g = graphs.for_state(state(AMAN, solved=True), "English")
    assert "text" in marks(g)
    assert "x = 0" in spec(g) and "x = 3" in spec(g) and "x = 0" in g["caption"]


# ---------------------------------------------------------------- AP
def test_ap_graph_shows_first_five_terms_and_not_the_answer():
    g = graphs.for_state(state(RIYA), "English")
    data = json.loads(spec(g))
    values = [row for ds in data["datasets"].values() for row in ds]
    assert max(r["n"] for r in values) == 5
    assert "98" not in spec(g) and "98" not in g["caption"]
    assert "your formula gives 8, but the first term is 3" in g["caption"]


def test_solved_ap_graph_marks_the_answer():
    g = graphs.for_state(state(RIYA, solved=True), "English")
    assert "a20 = 98" in spec(g) and "98" in g["caption"]


def test_ap_caption_never_prints_a_value_that_is_the_answer():
    tricky = {**RIYA, "ref": {**RIYA["ref"], "answers": ["8"]}}     # pretend the answer were 8
    assert "8" not in graphs.for_state(state(tricky), "English")["caption"]


# ---------------------------------------------------------------- when there is no graph
def test_not_graphable_means_no_panel():
    hcf = {"ref": {"target": "h", "question_sympy": "", "answers": ["4"], "givens": {}},
           "diag": {"all_correct": False, "first_error_line": 1}, "lines": [{"text": "HCF = 8", "sympy": "HCF = 8"}]}
    assert graphs.for_state(state(hcf), "English") is None
    assert graphs.for_state(state({**AMAN, "diag": {"all_correct": True, "first_error_line": None}}), "English") is None


# ---------------------------------------------------------------- unlock rules
@pytest.mark.parametrize("kw, open_", [
    ({}, False), ({"level": 1}, True), ({"confused": 1}, True), ({"graph_open": True}, True), ({"solved": True}, True)])
def test_graph_unlocks_as_a_representation_switch(kw, open_):
    assert graphs.unlocked({**state(AMAN), **kw}) is open_


# ---------------------------------------------------------------- Meri Copy log
def test_memory_records_what_the_copy_page_shows(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "MEMORY_FILE", tmp_path / "memory.json")
    media.remember("Aman", "divided by x", True, 3, note="x = 0 kho gaya", question="Solve 2x^2 = 6x",
                   line=2, self_located=False)
    (e,) = media.load_memory("aman")
    assert e["question"] == "Solve 2x^2 = 6x" and e["line"] == 2 and e["self_located"] is False
    assert e["hints_used"] == 3 and e["fixed_by_self"] is True and e["note"] == "x = 0 kho gaya"
