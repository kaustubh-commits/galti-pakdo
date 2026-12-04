"""How every session ends: recap -> one activity -> saved -> next question.

Recap: where the mistake was, why it was wrong, and the right method (shown only now,
after the student has solved it).

Activity, chosen by how the session went:
- found the right line themselves and never needed L2+  -> explain-back ("kya seekha?")
- tapped a wrong line / "No idea" / needed L2+           -> a BONUS question with the same
  structure and new numbers, made here from templates (no LLM) and checked by SymPy.
  Right -> "Ab pakka samajh aa gaya!". Wrong -> one hint. Wrong again -> the worked method.
"""
from __future__ import annotations

import random

import sympy as sp

from . import verify

TEXT = {
    "English": {
        "where": "Where the mistake was", "why": "Why it was wrong", "method": "The right way",
        "learned": "In your own words: what did you learn?",
        "bonus_intro": "One more, same idea, new numbers:",
        "bonus_right": "Now it's really clear.", "bonus_wrong": "Not yet. One hint:",
        "bonus_shown": "Here's how it goes. Look at each step:",
        "saved": "Session saved to Meri Copy", "next": "Next question",
        "m_zero": ["Bring every term to one side: {lhs} = 0",
                   "Take the common factor out instead of dividing by {x}",
                   "Each factor = 0 gives a root, so you get two answers"],
        "m_factor": ["Bring every term to one side", "Split the middle term and factorise",
                     "Each factor = 0 gives a root"],
        "m_ap": ["Find a (first term) and d (common difference)",
                 "The nth term is a + (n − 1)d: the first term has no d added yet",
                 "Put in the values of a, d and n"],
        "h_zero": "Don't divide by {x}: it could be 0. Move everything to one side and take {x} common.",
        "h_factor": "Split the middle term so the two parts multiply to the constant term.",
        "h_ap": "Use a + (n − 1)d. What are a and d here?",
    },
    "Hinglish": {
        "where": "Galti kahan thi", "why": "Kyun galat tha", "method": "Sahi tarika",
        "learned": "Apne shabdon mein batao, kya seekha?",
        "bonus_intro": "Ek aur, wahi idea, naye numbers:",
        "bonus_right": "Ab pakka samajh aa gaya!", "bonus_wrong": "Abhi nahi. Ek hint:",
        "bonus_shown": "Dekho kaise hota hai, har step pe dhyaan do:",
        "saved": "Session Meri Copy mein save ho gaya", "next": "Agla sawaal",
        "m_zero": ["Saare terms ek taraf laao: {lhs} = 0",
                   "{x} se divide mat karo, {x} common nikaalo",
                   "Har factor = 0 se ek root milta hai, toh do answers aate hain"],
        "m_factor": ["Saare terms ek taraf laao", "Middle term todo aur factorise karo",
                     "Har factor = 0 se ek root milta hai"],
        "m_ap": ["a (pehla term) aur d (common difference) pehchaano",
                 "nth term = a + (n − 1)d: pehle term mein abhi koi d nahi juda",
                 "a, d aur n ki values daalo"],
        "h_zero": "{x} se divide mat karo, woh 0 bhi ho sakta hai. Sab ek taraf laao aur {x} common nikaalo.",
        "h_factor": "Middle term aise todo ki dono hisson ka guna constant term ke barabar ho.",
        "h_ap": "a + (n − 1)d lagao. Yahan a aur d kya hain?",
    },
    "हिंदी": {
        "where": "गलती कहाँ थी", "why": "क्यों गलत था", "method": "सही तरीका",
        "learned": "अपने शब्दों में बताइए, क्या सीखा?",
        "bonus_intro": "एक और, वही विचार, नई संख्याएँ:",
        "bonus_right": "अब पक्का समझ आ गया।", "bonus_wrong": "अभी नहीं। एक संकेत:",
        "bonus_shown": "देखिए कैसे होता है, हर स्टेप पर ध्यान दीजिए:",
        "saved": "सत्र मेरी कॉपी में सेव हो गया", "next": "अगला प्रश्न",
        "m_zero": ["सभी पद एक तरफ़ लाइए: {lhs} = 0", "{x} से भाग मत दीजिए, {x} उभयनिष्ठ निकालिए",
                   "हर गुणनखंड = 0 से एक मूल मिलता है, तो दो उत्तर आते हैं"],
        "m_factor": ["सभी पद एक तरफ़ लाइए", "मध्य पद तोड़िए और गुणनखंड कीजिए", "हर गुणनखंड = 0 से एक मूल मिलता है"],
        "m_ap": ["a (पहला पद) और d (सार्व अंतर) पहचानिए", "n वाँ पद = a + (n − 1)d: पहले पद में अभी कोई d नहीं जुड़ा",
                 "a, d और n के मान रखिए"],
        "h_zero": "{x} से भाग मत दीजिए, वह 0 भी हो सकता है। सब एक तरफ़ लाइए और {x} उभयनिष्ठ निकालिए।",
        "h_factor": "मध्य पद ऐसे तोड़िए कि दोनों भागों का गुणनफल अचर पद के बराबर हो।",
        "h_ap": "a + (n − 1)d लगाइए। यहाँ a और d क्या हैं?",
    },
}


# The one rule per chapter that goes on top of a Meri Copy page (code templates, never the model).
RULE = {
    "English": {"ap": "a_n = a + (n − 1)d",
                "quad": "If ab = 0, then a = 0 or b = 0. Never divide by a variable that can be 0."},
    "Hinglish": {"ap": "a_n = a + (n − 1)d",
                 "quad": "Agar ab = 0, toh a = 0 ya b = 0. Jo variable 0 ho sakta hai, usse kabhi divide mat karo."},
    "हिंदी": {"ap": "a_n = a + (n − 1)d",
              "quad": "अगर ab = 0, तो a = 0 या b = 0। जो चर 0 हो सकता है, उससे कभी भाग मत दीजिए।"},
}


def rule(ref: dict, lang: str) -> str:
    """The chapter's key formula / rule for this question, or '' if no template fits."""
    k = kind(ref)
    return RULE[lang]["quad" if k in ("zero", "factor") else k] if k else ""


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def kind(ref: dict) -> str | None:
    """'zero' (ax² = bx, the lose-a-root trap), 'factor' (x² + bx + c = 0), 'ap', or None."""
    qs = ref.get("question_sympy") or ""
    if "=" in qs:
        x = sp.Symbol(ref["target"])
        try:
            obj = verify.parse(qs, (ref["target"],))
            poly = sp.Poly(sp.expand(obj.lhs - obj.rhs), x)
        except Exception:  # model-written equation that SymPy can't read: no template
            return None
        if poly.degree() == 2:
            return "zero" if poly.coeff_monomial(1) == 0 else "factor"
        return None
    g = ref.get("givens") or {}
    return "ap" if {"a", "d"} <= set(g) else None


def activity(state: dict) -> str:
    """'explain' for a student who found the line and never needed L2+, else 'bonus'."""
    if state["diag"].get("all_correct"):
        return "explain"
    if state.get("self_located") is True and state["level"] < 1 and kind(state["ref"]):
        return "explain"
    return "bonus" if kind(state["ref"]) else "explain"


def recap(state: dict, lang: str) -> dict:
    """Galti kahan thi / Kyun galat tha / Sahi tarika (the method only appears after solving)."""
    ref, diag, t = state["ref"], state["diag"], TEXT[lang]
    k = kind(ref)
    x = ref["target"]
    if k == "zero":
        obj = verify.parse(ref["question_sympy"], (x,))
        lhs = str(sp.expand(obj.lhs - obj.rhs)).replace("**", "^").replace("*", "")
        method = [s.format(x=x, lhs=lhs) for s in t["m_zero"]]
    elif k in ("factor", "ap"):
        method = list(t[f"m_{k}"])
    else:
        method = [str(s) for s in ref.get("solution_outline", [])][:4]
    line = diag.get("first_error_line")
    wrong = state["lines"][line - 1].get("text", "") if line else ""
    return {"where": (line, wrong), "why": diag.get("misconception", ""), "method": method}


def make_bonus(ref: dict, seed: str) -> dict | None:
    """Same structure, new numbers, built in code. Returns question, target, answers, hint key, steps."""
    k = kind(ref)
    rng = random.Random(seed)
    x = ref["target"]
    if k == "zero":                                       # a x² = b x, roots 0 and r
        obj = verify.parse(ref["question_sympy"], (x,))
        old = sp.Poly(sp.expand(obj.lhs - obj.rhs), sp.Symbol(x)).all_coeffs()
        while True:
            a, r = rng.randint(2, 6), rng.randint(2, 7)
            if [a, -a * r, 0] != [int(c) for c in old] and [-a, a * r, 0] != [int(c) for c in old]:
                break
        b = a * r
        return {"kind": k, "question": f"Solve {a}{x}² = {b}{x}", "target": x, "answers": ["0", str(r)],
                "steps": [f"{a}{x}² − {b}{x} = 0", f"{a}{x}({x} − {r}) = 0", f"{x} = 0  or  {x} = {r}"]}
    if k == "factor":                                     # (x - p)(x - q) = 0, p != q
        while True:
            p, q = sorted(rng.sample(range(1, 9), 2))
            if [str(p), str(q)] != sorted(ref["answers"], key=float):
                break
        return {"kind": k, "question": f"Solve {x}² − {p + q}{x} + {p * q} = 0", "target": x,
                "answers": [str(p), str(q)],
                "steps": [f"{x}² − {p}{x} − {q}{x} + {p * q} = 0", f"({x} − {p})({x} − {q}) = 0", f"{x} = {p}  or  {x} = {q}"]}
    if k == "ap":
        g = ref["givens"]
        while True:
            a, d, n = rng.randint(2, 9), rng.randint(2, 7), rng.randint(10, 25)
            if (a, d) != (int(sp.nsimplify(g["a"])), int(sp.nsimplify(g["d"]))):
                break
        ans = a + (n - 1) * d
        return {"kind": k, "question": f"Find the {_ordinal(n)} term of the AP {a}, {a + d}, {a + 2 * d}, …",
                "target": f"a{n}", "answers": [str(ans)],
                "steps": [f"a = {a}, d = {a + d} − {a} = {d}", f"a{n} = a + ({n} − 1)d = {a} + {n - 1} × {d}",
                          f"a{n} = {ans}"]}
    return None


def check_bonus(bonus: dict, reply: str) -> bool:
    """SymPy decides: the student's answer must give exactly the bonus answer set."""
    status, _ = verify.check_fix(reply, bonus["target"], bonus["answers"])   # handles bad input itself
    return status == "ok"


def hint(bonus: dict, lang: str) -> str:
    return TEXT[lang][f"h_{bonus['kind']}"].format(x=bonus["target"])
