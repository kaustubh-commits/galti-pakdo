"""SymPy checker tests. No API calls: these are the deterministic parts the tutor relies on."""
from tutor import verify as v

AP_GIVENS = {"a": "3", "d": "5", "n": "20"}


def statuses(checks):
    return [c.status for c in checks]


# ---------------------------------------------------------------- finding the wrong line
def test_quadratic_divide_by_x_loses_root_on_line_2():
    checks = v.check_lines(["2*x**2 = 6*x", "2*x = 6", "x = 3"], "x", ["0", "3"])
    assert statuses(checks) == ["ok", "wrong", "wrong"]
    assert v.first_error(checks).line_no == 2
    assert "loses x = 0" in checks[1].detail


def test_ap_wrong_formula_line_is_blamed_and_givens_line_is_ok():
    lines = ["a = 3, d = 5", "a20 = a + 20*d", "a20 = 3 + 20 * 5", "a20 = 103"]
    checks = v.check_lines(lines, "a20", ["98"], AP_GIVENS)
    assert statuses(checks) == ["ok", "wrong", "wrong", "wrong"]
    assert v.first_error(checks).line_no == 2


def test_givens_line_with_a_wrong_value_is_wrong():
    checks = v.check_lines(["a = 3, d = 4"], "a20", ["98"], AP_GIVENS)
    assert checks[0].status == "wrong" and "d should be 5" in checks[0].detail


def test_all_correct_attempt_is_not_blamed():
    lines = ["x**2 - 2*x - 3*x + 6 = 0", "x*(x - 2) - 3*(x - 2) = 0", "(x - 2)*(x - 3) = 0", "x = 2, 3"]
    assert statuses(v.check_lines(lines, "x", ["2", "3"])) == ["ok"] * 4


def test_annotation_is_stripped_not_parsed_as_maths():
    # used to parse silently as 2x = 6*b*d**2*e*i**2*v*x*y
    checks = v.check_lines(["2x = 6 (divide by x)"], "x", ["0", "3"])
    assert checks[0].status == "wrong" and checks[0].solutions == [3]


def test_unusable_model_sympy_falls_back_to_written_text():
    assert v.checkable("Eq(x, [2, 3])", "x = 2, 3") == "x = 2, 3"
    assert v.checkable("2*x = 6", "2x = 6 (divide by x)") == "2*x = 6"


# ---------------------------------------------------------------- judging a student's fix
def test_bare_wrong_number_is_rejected():
    # the original bug: any bare number was accepted as a correct fix
    status, _ = v.check_fix("100", "a20", ["98"], AP_GIVENS)
    assert status == "wrong"


def test_bare_right_number_is_accepted():
    assert v.check_fix("98", "a20", ["98"], AP_GIVENS)[0] == "ok"


def test_corrected_ap_formula_is_accepted():
    assert v.check_fix("a20 = a + 19d", "a20", ["98"], AP_GIVENS)[0] == "ok"
    assert v.check_fix("a20 = a + (n-1)d", "a20", ["98"], AP_GIVENS)[0] == "ok"


def test_finding_the_lost_root_is_progress_not_a_mistake():
    status, why = v.check_fix("x = 0", "x", ["0", "3"], already=["3"])
    assert status == "progress" and "found x = 0" in why


def test_repeating_the_old_answer_is_not_progress():
    assert v.check_fix("x = 3", "x", ["0", "3"], already=["3"])[0] == "wrong"


def test_full_fix_and_final_answers_are_ok():
    for fix in ["2x(x-3)=0", "2x^2 - 6x = 0", "x = 0, 3", "x = 0 aur 3", "x = 0 ya x = 3"]:
        assert v.check_fix(fix, "x", ["0", "3"], already=["3"])[0] == "ok", fix


def test_wrong_value_is_wrong_even_if_it_also_has_a_right_one():
    assert v.check_fix("x = 0, 2", "x", ["0", "3"], already=["3"])[0] == "wrong"


def test_final_answer_form():
    assert v.is_final_answer("x = 0, 3", "x")
    assert v.is_final_answer("a20 = 98", "a20")
    assert not v.is_final_answer("2x(x-3) = 0", "x")
    assert not v.is_final_answer("a20 = a + 19d", "a20")


# ---------------------------------------------------------------- reading chat messages
def test_hinglish_chatter_is_not_mistaken_for_maths():
    assert not v.looks_like_math("line 2 galat hai kya?", "x")
    assert not v.looks_like_math("samajh nahi aaya", "x")
    assert v.looks_like_math("x = 0 bhi ho sakta hai?", "x")
    assert v.clean_line("x = 0 bhi ho sakta hai?") == "x = 0"
