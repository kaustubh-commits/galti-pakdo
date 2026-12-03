"""Symbolic checking of a student's handwritten steps with SymPy.

Core idea: every correct line of working must keep exactly the same answer set
as the original problem. The first line whose answer set changes (a root is
lost, a wrong value appears) is where the student's thinking broke.

This is deterministic, so the LLM is never the only judge of "this line is wrong".
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


@dataclass
class LineCheck:
    line_no: int
    text: str
    status: str  # "ok" | "wrong" | "unverifiable"
    detail: str = ""
    solutions: list = field(default_factory=list)


def parse(s: str, names: tuple[str, ...] = ()):
    """Parse 'lhs = rhs' into an Eq, or a plain expression.

    `names` are multi-letter symbols (like a20, S_n) that must not be split into a*20.
    """
    import re
    auto = re.findall(r"\b[A-Za-z]_?\w*\d\w*\b|\b[A-Za-z]_\w+\b", s)
    local = {n: sp.Symbol(n) for n in (*names, *auto)}
    s = s.strip().replace("−", "-").replace("×", "*").replace("÷", "/").replace("²", "^2")
    if "=" in s:
        lhs, rhs = s.split("=", 1)
        return sp.Eq(parse_expr(lhs, local_dict=local, transformations=TRANSFORMS),
                     parse_expr(rhs, local_dict=local, transformations=TRANSFORMS), evaluate=False)
    return parse_expr(s, local_dict=local, transformations=TRANSFORMS)


_WORDY_PARENS = re.compile(r"\([^()]*[A-Za-z]{3,}[^()]*\)")       # "(divide by x)", "(using a+(n-1)d)"
_TRAILING_WORDS = re.compile(r"(\s+[A-Za-z]{2,}[.?!]*)+[\s.?!]*$")  # "x = 0 bhi ho sakta hai?"
_LEADING_WORDS = re.compile(r"^\s*([A-Za-z]{3,}[,:]?\s+)+")             # "maybe x = 0", "toh 2x = 6"


def clean_line(s: str) -> str:
    """Strip what a student writes AROUND the maths so it can't be parsed as maths.

    Without this, '2x = 6 (divide by x)' parses silently as 2x = 6*b*d**2*e*i**2*v*x*y.
    """
    s = (s or "").replace("$", "").replace("\\cdot", "*").replace("\\times", "*")
    s = _WORDY_PARENS.sub("", s)
    s = _TRAILING_WORDS.sub("", s)
    if "=" in s or re.search(r"\d", s):          # only strip leading words off actual maths
        s = _LEADING_WORDS.sub("", s)
    return s.strip(" .?!")


def checkable(sympy_str: str, text: str, target: str = "x") -> str:
    """Pick the string the checker should use for one handwritten line.

    The model's 'sympy' field is preferred, but it is sometimes unusable (e.g. 'Eq(x, [2, 3])'
    for 'x = 2, 3'); then fall back to the line as written. Returns '' if nothing parses.
    """
    for cand in (clean_line(sympy_str), clean_line(text)):
        if not cand:
            continue
        try:
            if answer_list(cand, target) is not None:
                return cand
        except Exception:  # noqa: BLE001
            pass
        try:
            parse(cand, (target,))
            return cand
        except Exception:  # noqa: BLE001
            continue
    return clean_line(sympy_str) or clean_line(text)


def givens_line(raw: str, target: str, givens: dict[str, str] | None) -> str | None:
    """A line that only writes down known values, like 'a = 3, d = 5'.

    Returns None if it isn't such a line, '' if every value matches the question, or a
    short reason if one doesn't. Without this, the line can't be parsed, becomes
    'unverifiable', and the LLM is allowed to blame it even though it is correct.
    """
    if not givens:
        return None
    pairs = [p.strip() for p in re.split(r"[,;]|\band\b", raw) if p.strip()]
    found = []
    for p in pairs:
        m = re.fullmatch(r"([A-Za-z]\w*)\s*=\s*([^=]+)", p)
        if not m or m.group(1) == target or m.group(1) not in givens:
            return None
        found.append((m.group(1), m.group(2)))
    bad = []
    for name, val in found:
        try:
            if sp.simplify(sp.nsimplify(parse(val)) - sp.nsimplify(parse(givens[name]))) != 0:
                bad.append(f"{name} should be {givens[name]}, not {val.strip()}")
        except Exception:  # noqa: BLE001
            return None
    return "; ".join(bad)


def is_final_answer(line: str, target: str) -> bool:
    """'x = 0, 3' or 'a20 = 98': the unknown alone on one side, plain numbers on the other."""
    line = clean_line(line)
    try:
        if answer_list(line, target) is not None:
            return True
        obj = parse(line, (target,))
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(obj, sp.Equality):
        return False
    var = sp.Symbol(target)
    return (obj.lhs == var and not obj.rhs.free_symbols) or (obj.rhs == var and not obj.lhs.free_symbols)


def answer_list(raw: str, target: str):
    """Read final-answer lines like 'x = 2, 3' or 'x = 0 or x = 3' as a set of values."""
    import re
    t = re.sub(r"\s+(and|or|aur|ya|&)\s+", ",", raw, flags=re.I).replace(";", ",")   # Hinglish too
    parts = [p.strip() for p in t.split(",") if p.strip()]
    if len(parts) < 2:
        return None
    vals = []
    for p in parts:
        p = re.sub(rf"^\s*{re.escape(target)}\s*=", "", p)
        if "=" in p:
            return None
        vals.append(sp.nsimplify(parse(p)))
    return sp.FiniteSet(*vals)


def solution_set(eq, var: sp.Symbol):
    """Real solution set of an equation for `var` (FiniteSet or None if not finite)."""
    sols = sp.solveset(eq.lhs - eq.rhs, var, domain=sp.S.Reals)
    return sols if isinstance(sols, sp.FiniteSet) else None


def _num_equal(a, b, syms, trials=5) -> bool:
    """Numeric spot-check that two expressions agree for random values."""
    for _ in range(trials):
        subs = {s: sp.Rational(random.randint(1, 50), random.randint(1, 7)) for s in syms}
        try:
            if abs(complex(sp.N((a - b).subs(subs)))) > 1e-9:
                return False
        except (TypeError, ValueError):
            return False
    return True


def check_lines(lines: list[str], target: str, reference: list[str],
                givens: dict[str, str] | None = None) -> list[LineCheck]:
    """Check each student line against the reference answer set.

    lines     : SymPy-style strings, one per handwritten line (e.g. "2*x**2 = 6*x")
    target    : the unknown being solved for (e.g. "x" or "a20")
    reference : correct answers as strings (e.g. ["0", "3"]); verified separately
    givens    : known values from the question, e.g. {"a": "3", "d": "5", "n": "20"},
                substituted so formula lines like "a20 = a + 20d" can be judged too
    """
    names = (target, *(givens or {}).keys())
    subs = {sp.Symbol(k): sp.nsimplify(parse(v)) for k, v in (givens or {}).items()}
    var = sp.Symbol(target)
    ref = sp.FiniteSet(*[sp.nsimplify(parse(r)) for r in reference])
    results: list[LineCheck] = []
    prev_expr = None

    for i, raw in enumerate(lines, start=1):
        raw = clean_line(raw)
        given = givens_line(raw, target, givens)
        if given is not None:                       # "a = 3, d = 5": compare with the question
            results.append(LineCheck(i, raw, "ok" if given == "" else "wrong", given))
            continue
        try:
            values = answer_list(raw, target)
        except Exception:  # noqa: BLE001
            values = None
        if values is not None:
            ok = values == ref
            results.append(LineCheck(i, raw, "ok" if ok else "wrong",
                                     "" if ok else f"final answer set {set(values)} is not right",
                                     solutions=sorted(values, key=str)))
            continue
        try:
            obj = parse(raw, names)
            if subs:
                obj = obj.subs(subs)
        except Exception as e:  # noqa: BLE001 - student notation can be anything
            results.append(LineCheck(i, raw, "unverifiable", f"could not parse: {e}"))
            continue

        try:
            results.append(_judge(i, raw, obj, var, ref, target, prev_expr))
        except Exception as e:  # noqa: BLE001
            results.append(LineCheck(i, raw, "unverifiable", f"could not check: {e}"))
        if not isinstance(obj, (sp.Equality, sp.logic.boolalg.BooleanAtom)):
            prev_expr = obj if (prev_expr is None or results[-1].status == "ok") else prev_expr
    return results


def _judge(i, raw, obj, var, ref, target, prev_expr) -> LineCheck:
    """Decide whether one parsed line is ok / wrong / unverifiable."""
    if obj in (sp.true, sp.false):  # equation became pure arithmetic after substitution
        ok = obj == sp.true
        return LineCheck(i, raw, "ok" if ok else "wrong", "" if ok else "this equality is not true")

    if isinstance(obj, sp.Equality):
        free = (obj.lhs - obj.rhs).free_symbols
        if free - {var}:
            # still has unknowns we can't pin down (e.g. a general formula): don't guess
            return LineCheck(i, raw, "unverifiable", "contains other unknowns")
        if not free:
            ok = sp.simplify(obj.lhs - obj.rhs) == 0
            return LineCheck(i, raw, "ok" if ok else "wrong", "" if ok else "this equality is not true")
        sols = solution_set(obj, var)
        if sols is None:
            return LineCheck(i, raw, "unverifiable", "no finite solution set")
        if sols == ref:
            return LineCheck(i, raw, "ok", solutions=sorted(sols, key=str))
        parts = []
        if ref - sols:
            parts.append(f"loses {target} = {', '.join(map(str, ref - sols))}")
        if sols - ref:
            parts.append(f"gives wrong value {target} = {', '.join(map(str, sols - ref))}")
        return LineCheck(i, raw, "wrong", "; ".join(parts), solutions=sorted(sols, key=str))

    # expression simplification problems: each line must equal the previous correct one
    if prev_expr is None:
        return LineCheck(i, raw, "ok")
    syms = obj.free_symbols | prev_expr.free_symbols
    same = sp.simplify(obj - prev_expr) == 0 or _num_equal(obj, prev_expr, syms)
    return LineCheck(i, raw, "ok" if same else "wrong", "" if same else "not equal to the previous line")


def first_error(results: list[LineCheck]) -> LineCheck | None:
    return next((r for r in results if r.status == "wrong"), None)


def verify_reference(question_sympy: str | None, target: str, reference: list[str]) -> bool:
    """If the question itself is an equation, confirm the LLM's reference answers with SymPy."""
    if not question_sympy or "=" not in question_sympy:
        return True  # nothing to verify against (e.g. AP word problem) - trust + flag
    try:
        sols = solution_set(parse(question_sympy, (target,)), sp.Symbol(target))
        return sols == sp.FiniteSet(*[sp.nsimplify(parse(r)) for r in reference])
    except Exception:  # noqa: BLE001
        return False


def claimed_values(line: str, target: str, givens: dict[str, str] | None = None):
    """The set of values of `target` a student's line commits to, or None if it doesn't
    pin any down (e.g. '2x' or a general formula).

    '98' and 'x = 3' and 'x = 0, 3' and '2x(x-3) = 0' all claim values. A bare number is
    read as 'target = number' -- previously it parsed as an expression, nothing was there
    to compare it with, and ANY number was accepted as a correct fix.
    """
    line = clean_line(line)
    values = answer_list(line, target)
    if values is not None:
        return set(values)
    names = (target, *(givens or {}).keys())
    subs = {sp.Symbol(k): sp.nsimplify(parse(v)) for k, v in (givens or {}).items()}
    obj = parse(line, names)
    obj = obj.subs(subs) if subs else obj
    var = sp.Symbol(target)
    if isinstance(obj, sp.Equality):
        if (obj.lhs - obj.rhs).free_symbols != {var}:
            return None
        sols = solution_set(obj, var)
        return set(sols) if sols is not None else None
    if isinstance(obj, sp.Expr) and not obj.free_symbols:      # a bare value: '98'
        return {sp.nsimplify(obj)}
    return None


def check_fix(fix: str, target: str, reference: list[str],
              givens: dict[str, str] | None = None,
              already: list | None = None) -> tuple[str, str]:
    """Judge a student's new attempt at their wrong line.

    Returns (status, why), status one of:
      "ok"       - same answer set as the reference: nothing lost, nothing wrong
      "progress" - only correct values, and at least one they did NOT have before
                   (Aman typing 'x = 0': the root he lost; not a mistake to punish)
      "wrong"    - a wrong value, or nothing new
    `already` = the values the student's original wrong line had (e.g. [3]).
    """
    try:
        ref = {sp.nsimplify(parse(r)) for r in reference}
        vals = claimed_values(fix, target, givens)
    except Exception as e:  # noqa: BLE001
        return "wrong", f"could not read that ({e})"
    if vals is None:
        return "wrong", "this line doesn't pin down a value yet"
    vals = {sp.nsimplify(v) for v in vals}
    if vals == ref:
        return "ok", "correct"
    extra, lost = vals - ref, ref - vals
    if extra:
        return "wrong", f"gives wrong value {target} = {', '.join(map(str, sorted(extra, key=str)))}"
    old = {sp.nsimplify(v) for v in (already or [])}
    if vals and not vals <= old:
        return "progress", f"found {target} = {', '.join(map(str, sorted(vals - old, key=str)))}; still missing {len(lost)} value(s)"
    return "wrong", f"still loses {target} = {', '.join(map(str, sorted(lost, key=str)))}"


def looks_like_math(text: str, target: str = "x") -> bool:
    t = clean_line(text)                     # 'x = 0 bhi' -> 'x = 0'
    if "=" not in t and t != text.strip(" .?!"):
        return False                         # 'line 2 galat hai kya?' is a question, not the value 2
    if not t or len(t) > 80 or not any(c.isdigit() or c in "=+-*/^()" for c in t):
        return False
    try:
        parse(t, (target,))
        return True
    except Exception:  # noqa: BLE001
        return False
