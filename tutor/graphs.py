"""'Graph se dekho': the same mistake, shown as a picture instead of algebra.

A representation switch for a student who is stuck (hint level L2 or "samajh nahi aaya"):
- equation in x: the ORIGINAL question as y = lhs - rhs next to the student's wrong line.
  Every root is a place the curve crosses zero, so "lost a root" becomes "one crossing
  went missing".
- AP: dots for the real terms n = 1..5 next to the student's formula. Their n = 1 dot
  doesn't sit on the first term.

Leak guard: until the student has solved it, the equation chart has NO numbers on the
axes, NO root labels and no line at x = 0 (that would point at x = 0), and the AP chart
never shows the asked-for term. After solving, the full labelled chart is the reward.
Pure SymPy + numpy + Altair (ships with Streamlit). No LLM call.
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import sympy as sp

from . import verify

INK, RED_PEN, MUTED, HAIR = "#1e3a8a", "#c62828", "#7b7266", "#e2dacb"
CHART_HEIGHT = 240
SAMPLES = 241            # points per curve
PAD = 2.5                # x-range padding around the roots
MIN_SPAN = 7.0           # narrowest x-range, so a single root still shows a curve
AP_TERMS = 5             # terms shown while unsolved

TEXT = {
    "English": {"orig": "Original question", "yours": "Your line", "real": "Real terms", "formula": "Your formula",
                "count": "The original crosses zero {N}, your line crosses {M}. {where}",
                "lost": "Where did {k} go?", "extra": "Where did the extra one come from?",
                "same": "Same count, but do they cross in the same places?",
                "ap": "At n = 1 your formula gives {f1}, but the first term is {a}. Which one should it match?",
                "ap_plain": "Look at n = 1: does your formula give the first term?",
                "solved_eq": "The original crosses zero at {roots}: those are your answers.",
                "solved_ap": "The real terms climb by {d} each time and reach {t} = {ans} at n = {n}.",
                "times": {1: "once", 2: "twice"}, "times_n": "{n} times", "one": "one"},
    "Hinglish": {"orig": "Original question", "yours": "Aapki line", "real": "Asli terms", "formula": "Aapka formula",
                 "count": "Original zero ko {N} cross karta hai, aapki line {M}. {where}",
                 "lost": "{k} kahan gaya?", "extra": "Extra wala kahan se aaya?",
                 "same": "Ginti same hai, par kya dono same jagah cross karte hain?",
                 "ap": "n = 1 pe aapka formula {f1} deta hai, par pehla term {a} hai. Kise match karna chahiye?",
                 "ap_plain": "n = 1 dekho: kya aapka formula pehla term deta hai?",
                 "solved_eq": "Original zero ko {roots} pe cross karta hai: yahi aapke answers hain.",
                 "solved_ap": "Asli terms har baar {d} badhte hain aur n = {n} pe {t} = {ans} tak pahunchte hain.",
                 "times": {1: "ek baar", 2: "do baar"}, "times_n": "{n} baar", "one": "Ek"},
    "हिंदी": {"orig": "मूल प्रश्न", "yours": "आपकी लाइन", "real": "असली पद", "formula": "आपका सूत्र",
              "count": "मूल समीकरण शून्य को {N} काटता है, आपकी लाइन {M}। {where}",
              "lost": "{k} कहाँ गया?", "extra": "अतिरिक्त वाला कहाँ से आया?",
              "same": "गिनती बराबर है, पर क्या दोनों एक ही जगह काटते हैं?",
              "ap": "n = 1 पर आपका सूत्र {f1} देता है, पर पहला पद {a} है। किसे मेल खाना चाहिए?",
              "ap_plain": "n = 1 देखिए: क्या आपका सूत्र पहला पद देता है?",
              "solved_eq": "मूल समीकरण शून्य को {roots} पर काटता है: यही आपके उत्तर हैं।",
              "solved_ap": "असली पद हर बार {d} बढ़ते हैं और n = {n} पर {t} = {ans} तक पहुँचते हैं।",
              "times": {1: "एक बार", 2: "दो बार"}, "times_n": "{n} बार", "one": "एक"},
}


def _times(lang: str, n: int) -> str:
    return TEXT[lang]["times"].get(n) or TEXT[lang]["times_n"].format(n=n)


def _num(v) -> str:
    v = sp.nsimplify(v)
    return str(int(v)) if v.is_integer else str(sp.N(v, 3))


def _style(chart: alt.Chart) -> alt.Chart:
    return (chart.properties(height=CHART_HEIGHT)
            .configure(background="transparent", font="Mukta")
            .configure_view(stroke=None)
            .configure_axis(gridColor=HAIR, domainColor=HAIR, tickColor=HAIR, labelColor=MUTED, titleColor=MUTED)
            .configure_legend(orient="top", title=None, labelColor=MUTED, symbolStrokeWidth=3,
                              symbolOpacity=1))       # legend in full colour even where the line is faded


# ---------------------------------------------------------------- equation in x
def _expr(line: str, x: sp.Symbol):
    obj = verify.parse(verify.clean_line(line), (x.name,))
    if not isinstance(obj, sp.Equality):
        return None
    f = sp.expand(obj.lhs - obj.rhs)
    return f if f.free_symbols == {x} else None


def equation(question_sympy: str, wrong_line: str, target: str, *, solved: bool, lang: str) -> dict | None:
    x = sp.Symbol(target)
    f, g = _expr(question_sympy, x), _expr(wrong_line, x)
    if f is None or g is None:
        return None
    rf, rg = verify.solution_set(sp.Eq(f, 0), x), verify.solution_set(sp.Eq(g, 0), x)
    if rf is None or rg is None or not rf:
        return None
    pts = [float(r) for r in (*rf, *rg)]
    lo, hi = min(pts) - PAD, max(pts) + PAD
    if hi - lo < MIN_SPAN:
        mid = (hi + lo) / 2
        lo, hi = mid - MIN_SPAN / 2, mid + MIN_SPAN / 2
    xs = np.linspace(lo, hi, SAMPLES)
    t = TEXT[lang]
    curves = pd.concat([pd.DataFrame({"x": xs, "y": np.asarray(sp.lambdify(x, e, "numpy")(xs), dtype=float) * np.ones_like(xs),
                                      "series": name})
                        for e, name in ((f, t["orig"]), (g, t["yours"]))])
    roots = pd.DataFrame([{"x": float(r), "y": 0.0, "series": t["orig"]} for r in rf]
                         + [{"x": float(r), "y": 0.0, "series": t["yours"]} for r in rg])
    color = alt.Color("series:N", scale=alt.Scale(domain=[t["orig"], t["yours"]], range=[INK, RED_PEN]))
    axis = alt.Axis(labels=solved, ticks=solved, title=None, grid=solved)
    xenc = alt.X("x:Q", axis=axis, scale=alt.Scale(domain=[lo, hi], nice=False))
    yenc = alt.Y("y:Q", axis=axis)
    layers = [
        alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color=MUTED, strokeDash=[4, 4]).encode(y="y:Q"),  # zero line only
        alt.Chart(curves).mark_line(strokeWidth=2.5).encode(x=xenc, y=yenc, color=color, detail="series:N"),
        alt.Chart(roots).mark_point(filled=True, size=90, opacity=1).encode(x="x:Q", y="y:Q", color=color),
    ]
    if solved:   # the reward: the answers marked where the original crosses zero
        lab = pd.DataFrame([{"x": float(r), "y": 0.0, "label": f"{target} = {_num(r)}"} for r in rf])
        layers.append(alt.Chart(lab).mark_text(dy=-14, fontSize=14, fontWeight=500, color=INK)
                      .encode(x="x:Q", y="y:Q", text="label:N"))
        caption = t["solved_eq"].format(roots=", ".join(f"{target} = {_num(r)}" for r in sorted(rf, key=float)))
    else:
        n, m = len(rf), len(rg)
        where = (t["lost"].format(k=t["one"] if n - m == 1 else n - m) if m < n
                 else t["extra"] if m > n else t["same"])
        caption = t["count"].format(N=_times(lang, n), M=_times(lang, m), where=where)
    return {"kind": "equation", "chart": _style(alt.layer(*layers)), "caption": caption}


# ---------------------------------------------------------------- arithmetic progression
def ap(givens: dict, wrong_line: str, target: str, answers: list[str], *, solved: bool, lang: str) -> dict | None:
    if not {"a", "d"} <= set(givens):
        return None
    a, d = sp.nsimplify(verify.parse(givens["a"])), sp.nsimplify(verify.parse(givens["d"]))
    n_ask = int(sp.nsimplify(verify.parse(givens["n"]))) if "n" in givens else None
    obj = verify.parse(verify.clean_line(wrong_line), (target, "a", "d", "n"))
    if not isinstance(obj, sp.Equality) or obj.lhs != sp.Symbol(target):
        return None
    n = sp.Symbol("n")
    formula = obj.rhs
    if n_ask:   # the student wrote the asked n as a number (a + 20d): read it as n
        formula = formula.xreplace({sp.Integer(n_ask): n})
    formula = formula.subs({sp.Symbol("a"): a, sp.Symbol("d"): d})
    if formula.free_symbols != {n}:
        return None
    def real(k):
        return a + (k - 1) * d

    last = n_ask if solved and n_ask else AP_TERMS
    ks = range(1, last + 1)
    if all(sp.simplify(formula.subs(n, k) - real(k)) == 0 for k in range(1, 6)):
        return None                                                     # nothing to see: formulas agree
    t = TEXT[lang]
    rows = ([{"n": k, "value": float(real(k)), "series": t["real"]} for k in ks]
            + [{"n": k, "value": float(formula.subs(n, k)), "series": t["formula"]} for k in ks])
    scale = alt.Scale(domain=[t["real"], t["formula"]], range=[INK, RED_PEN])
    color = alt.Color("series:N", scale=scale)
    base = alt.Chart(pd.DataFrame(rows)).encode(
        x=alt.X("n:O", axis=alt.Axis(title="n", labelAngle=0)), y=alt.Y("value:Q", axis=alt.Axis(title=None)), color=color)
    layers = [base.mark_line(strokeWidth=1.5, opacity=0.5), base.mark_point(filled=True, size=90, opacity=1)]
    f1, ans = formula.subs(n, 1), [sp.nsimplify(verify.parse(x)) for x in answers]
    if solved and n_ask:
        lab = pd.DataFrame([{"n": n_ask, "value": float(real(n_ask)), "label": f"{target} = {_num(real(n_ask))}"}])
        layers.append(alt.Chart(lab).mark_text(dy=-16, fontSize=14, fontWeight=500, color=INK)
                      .encode(x="n:O", y="value:Q", text="label:N"))
        caption = t["solved_ap"].format(d=_num(d), t=target, ans=_num(real(n_ask)), n=n_ask)
    elif sp.nsimplify(f1) in ans or a in ans:
        caption = t["ap_plain"]                                          # never print the answer, even by accident
    else:
        caption = t["ap"].format(f1=_num(f1), a=_num(a))
    return {"kind": "ap", "chart": _style(alt.layer(*layers)), "caption": caption}


# ---------------------------------------------------------------- entry point
def for_state(state: dict, lang: str) -> dict | None:
    """The graph for this tutoring session, or None if the question isn't graphable."""
    ref, diag = state["ref"], state["diag"]
    if diag.get("all_correct") or not diag.get("first_error_line"):
        return None
    wrong = state["lines"][diag["first_error_line"] - 1]
    wrong_line = wrong.get("sympy") or wrong.get("text", "")
    try:
        if "=" in (ref.get("question_sympy") or ""):
            return equation(ref["question_sympy"], wrong_line, ref["target"], solved=state["solved"], lang=lang)
        if ref.get("givens"):
            return ap(ref["givens"], wrong_line, ref["target"], ref["answers"], solved=state["solved"], lang=lang)
    except Exception:  # the graph is optional: a question it can't draw must not break the lesson
        return None
    return None


def unlocked(state: dict) -> bool:
    """A representation switch for a stuck student: from hint L2, after a confused message,
    when they ask for it, and always once solved."""
    return state["solved"] or state["level"] >= 1 or state["confused"] > 0 or state.get("graph_open", False)
