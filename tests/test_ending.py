"""Session ending: recap, explain-back vs bonus, bonus questions built in code and checked by SymPy."""
import sympy as sp
import pytest

from tutor import ending, verify

ZERO = {"target": "x", "question_sympy": "2*x**2 = 6*x", "answers": ["0", "3"], "givens": {}}
FACTOR = {"target": "x", "question_sympy": "x**2 - 5*x + 6 = 0", "answers": ["2", "3"], "givens": {}}
AP = {"target": "a20", "question_sympy": "", "answers": ["98"], "givens": {"a": "3", "d": "5", "n": "20"}}
HCF = {"target": "h", "question_sympy": "", "answers": ["4"], "givens": {}}


def st(ref=ZERO, self_located=True, level=0, all_correct=False):
    return {"ref": ref, "self_located": self_located, "level": level, "question": "q",
            "diag": {"all_correct": all_correct, "first_error_line": 2, "misconception": "divided by x"},
            "lines": [{"text": "2x^2 = 6x"}, {"text": "2x = 6 (divide by x)"}]}


def test_kinds():
    assert [ending.kind(r) for r in (ZERO, FACTOR, AP, HCF)] == ["zero", "factor", "ap", None]


@pytest.mark.parametrize("kw, act", [
    ({}, "explain"),                                  # found the line, never needed L2+
    ({"self_located": False}, "bonus"),               # tapped a wrong line
    ({"self_located": None}, "bonus"),                # 'No idea' / checker unsure
    ({"level": 1}, "bonus"),                          # needed L2+
    ({"all_correct": True}, "explain"),
    ({"ref": HCF, "self_located": False}, "explain"),  # no template for this kind: explain-back instead
])
def test_which_activity(kw, act):
    assert ending.activity(st(**kw)) == act


def test_recap_has_where_why_and_the_method():
    r = ending.recap(st(), "Hinglish")
    assert r["where"] == (2, "2x = 6 (divide by x)") and r["why"] == "divided by x"
    assert any("common" in m for m in r["method"]) and "2x^2 - 6x" in r["method"][0]


def _solve_question(b):
    """Independent check: solve the generated question text with SymPy."""
    if b["kind"] == "ap":
        nums = [int(v) for v in b["question"].split("AP ")[1].split(",")[:2]]
        n = int("".join(ch for ch in b["question"].split("Find the ")[1].split(" ")[0] if ch.isdigit()))
        return {nums[0] + (n - 1) * (nums[1] - nums[0])}
    eq = verify.parse(b["question"].removeprefix("Solve ").replace("x²", "x^2"), ("x",))
    return set(verify.solution_set(eq, sp.Symbol("x")))


@pytest.mark.parametrize("ref", [ZERO, FACTOR, AP])
@pytest.mark.parametrize("seed", ["a", "b", "c", "Solve 2x^2 = 6x|bonus"])
def test_bonus_has_new_numbers_and_a_correct_answer_key(ref, seed):
    b = ending.make_bonus(ref, seed)
    assert b["kind"] == ending.kind(ref)
    assert {sp.nsimplify(a) for a in b["answers"]} == _solve_question(b)   # the key matches SymPy
    assert sorted(b["answers"]) != sorted(ref["answers"]) or b["question"] != ref.get("question_sympy")
    assert ending.make_bonus(ref, seed) == b                              # seeded: a demo replay is identical


def test_bonus_checking_is_sympy():
    b = ending.make_bonus(ZERO, "x")
    r = b["answers"][1]
    assert ending.check_bonus(b, f"x = 0, {r}") and ending.check_bonus(b, f"x = 0 aur {r}")
    assert not ending.check_bonus(b, f"x = {r}")          # lost the root again
    assert not ending.check_bonus(b, "100")
    a = ending.make_bonus(AP, "x")
    assert ending.check_bonus(a, a["answers"][0]) and ending.check_bonus(a, f'{a["target"]} = {a["answers"][0]}')
    assert not ending.check_bonus(a, str(int(a["answers"][0]) + 1))


@pytest.mark.parametrize("ref", [ZERO, FACTOR])
def test_hint_never_gives_the_bonus_answer(ref):
    b = ending.make_bonus(ref, "x")
    for lang in ("English", "Hinglish", "हिंदी"):
        h = ending.hint(b, lang)
        assert not any(f"= {a}" in h or f"={a}" in h for a in b["answers"])
