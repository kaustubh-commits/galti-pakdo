"""'Kahan se aaya, kahan jayega': where a mistake comes from, and where the idea leads.

Pure code over data/roadmap.json (NCERT Class 9-10 chapters + Class 11-12 JEE / Commerce
topics, edge [a, b] = "a is needed for b"). Nothing here calls the LLM, and no prompt was
changed, so the response cache stays valid:
  chapter_for()  question text -> the chapter it belongs to       (keyword rules)
  gap_for()      misconception  -> the earlier chapter it comes from (keyword rules)
  sentence()     one line for the student, in their language
  dot()          a Graphviz picture: chapter red, gap source + prerequisites amber,
                 what it unlocks green, everything else faded
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

ROADMAP_FILE = Path(__file__).resolve().parent.parent / "data" / "roadmap.json"


@lru_cache(maxsize=1)
def load() -> dict:
    data = json.loads(ROADMAP_FILE.read_text())
    data["by_id"] = {n["id"]: n for n in data["nodes"]}
    return data


def _children(node: str) -> list[str]:
    return [b for a, b in load()["edges"] if a == node]


def _parents(node: str) -> list[str]:
    return [a for a, b in load()["edges"] if b == node]


def _walk(node: str, step) -> list[str]:
    seen, todo = [], list(step(node))
    while todo:
        n = todo.pop(0)
        if n not in seen:
            seen.append(n)
            todo += step(n)
    return seen


def ancestors(node: str) -> list[str]:
    """Everything needed before `node` (nearest first)."""
    return _walk(node, _parents)


def descendants(node: str) -> list[str]:
    """Everything `node` is needed for (nearest first)."""
    return _walk(node, _children)


def future(node: str) -> list[str]:
    """The Class 11-12 (JEE / Commerce) topics this chapter unlocks."""
    return [n for n in descendants(node) if load()["by_id"][n]["stream"] in ("jee", "commerce")]


def label(node: str) -> str:
    n = load()["by_id"][node]
    return f"{n['name']} ({load()['streams'][n['stream']].split(' (')[0].split(' ·')[0]})"


# ---------------------------------------------------------------- question -> chapter
# Order matters: specific before general (an AP question also says "term"; a heights
# question also says "tan"; "area of a sector" is also about circles).
CHAPTER_RULES: list[tuple[str, str]] = [
    ("c10_arithmetic_progressions", r"\bap\b|arithmetic progression|\bn\s*th term|common difference|"
                                    r"\b\d+\s*(st|nd|rd|th)\s+term|\ba_?\d+\b|\ba_n\b|\bs_?\d+\b|\bs_n\b|sum of (the )?first"),
    ("c10_applications_trigonometry", r"angle of (elevation|depression)|\btower\b|height of (the|a)\b"),
    ("c10_intro_trigonometry", r"\b(sin|cos|tan|cot|sec|cosec)\b|trigonometr"),
    ("c10_areas_circles", r"\bsector\b|segment of (a|the) circle|arc length|length of (the )?arc|minute hand|area of (the )?ring"),
    ("c10_circles", r"\btangents?\b"),
    ("c10_surface_areas_volumes", r"\bvolume\b|surface area|cylinder|\bcone\b|sphere|hemisphere|frustum|cuboid"),
    ("c10_probability", r"probability|\bdice?\b|\bdie\b|\bcoins?\b|\bcards?\b|at random"),
    ("c10_statistics", r"\bmean\b|\bmedian\b|\bmode\b|frequency|ogive|class interval"),
    ("c10_coordinate_geometry", r"distance formula|section formula|mid-?point|coordinates|distance between the points|divides the (line|join)"),
    ("c10_triangles", r"\bsimilar\b|basic proportionality|\bbpt\b|thales|pythagoras"),
    ("c10_real_numbers", r"\bhcf\b|\blcm\b|irrational|prime factori|euclid'?s division|fundamental theorem of arithmetic"),
    ("c10_quadratic_equations", r"quadratic|discriminant|[a-z]\s*(\^|\*\*)\s*2|[a-z]²"),
    ("c10_pair_linear_equations", r"pair of linear|two variables|simultaneous|elimination|substitution method|cross.?multiplication"),
    ("c10_polynomials", r"polynomial|zeroe?s of|\bp\(x\)"),
]


def chapter_for(question: str, lines: list[str] | None = None) -> str | None:
    """The chapter a question belongs to. Looks at the question first, then the working."""
    for text in (question, " ".join([question, *(lines or [])])):
        t = (text or "").lower()
        for node, pattern in CHAPTER_RULES:
            if re.search(pattern, t):
                return node
        # two equations in x and y, no squares: a pair of linear equations
        # ('2x' has no \b before x: a digit and a letter are both word characters)
        if t.count("=") >= 2 and re.search(r"(?<![a-z])x(?![a-z])", t) and re.search(r"(?<![a-z])y(?![a-z])", t):
            return "c10_pair_linear_equations"
    return None


# ---------------------------------------------------------------- misconception -> gap source
REASONS = {
    "zero_product": {
        "English": "a product is zero when any one factor is zero, so you can't divide by something that might be zero",
        "Hinglish": "jab guna zero ho toh koi bhi ek factor zero ho sakta hai, isliye jo zero ho sakta hai usse divide nahi karte",
        "हिंदी": "जब गुणनफल शून्य हो तो कोई भी एक गुणनखंड शून्य हो सकता है, इसलिए जो शून्य हो सकता है उससे भाग नहीं देते",
    },
    "linear_pattern": {
        "English": "a_n = a + (n−1)d is a straight-line pattern in n: at n = 1 it must give back a",
        "Hinglish": "a_n = a + (n−1)d ek straight-line pattern hai: n = 1 pe isse a hi milna chahiye",
        "हिंदी": "a_n = a + (n−1)d एक सीधी रेखा वाला पैटर्न है: n = 1 पर इससे a ही मिलना चाहिए",
    },
    "factorising": {
        "English": "factorisation and algebraic identities",
        "Hinglish": "factorisation aur algebraic identities",
        "हिंदी": "गुणनखंडन और बीजीय सर्वसमिकाएँ",
    },
    "number_ops": {
        "English": "signs and operations on real numbers",
        "Hinglish": "signs aur real numbers ke operations",
        "हिंदी": "चिह्न और वास्तविक संख्याओं पर संक्रियाएँ",
    },
    "basics": {
        "English": "the basics this chapter builds on",
        "Hinglish": "woh basics jin par yeh chapter khada hai",
        "हिंदी": "वे मूल बातें जिन पर यह अध्याय टिका है",
    },
}

GAP_RULES: list[tuple[str, str, str]] = [   # (pattern over misconception + error type, gap node, reason key)
    (r"divid\w*.{0,25}\bby\s*(x|the variable|a variable)|cancel\w*.{0,15}\b(x|variable)|lost_solution|"
     r"los[te]s?\s+(a |the )?(root|solution)", "c9_polynomials", "zero_product"),
    (r"n\s*-\s*1|a\s*\+\s*nd|\bnd\b|count\w* (the )?(terms|gaps|steps)|number of (terms|gaps|steps)",
     "c9_linear_equations", "linear_pattern"),
    (r"factor|middle term|splitting|identit|expan", "c9_polynomials", "factorising"),
    (r"sign_error|\bsigns?\b|negative|arithmetic|careless|calculation|multipl", "c9_number_systems", "number_ops"),
    (r"pythagor|similar", "c9_triangles", "basics"),
    (r"distance|section formula|coordinate", "c9_coordinate_geometry", "basics"),
    (r"\bmean\b|median|\bmode\b|frequency", "c9_statistics", "basics"),
]


def gap_for(chapter: str, misconception: str = "", error_type: str = "") -> tuple[str | None, str]:
    """(earlier chapter the mistake comes from, reason key). Falls back to the nearest
    Class 9 prerequisite of the chapter."""
    t = f"{misconception} {error_type}".lower()
    for pattern, node, reason in GAP_RULES:
        if re.search(pattern, t):
            return node, reason
    nine = [a for a in ancestors(chapter) if load()["by_id"][a]["stream"] == "class9"]
    return (nine[0], "basics") if nine else (None, "basics")


# ---------------------------------------------------------------- the one line for the student
def sentence(lang: str, chapter: str, gap: str | None, reason: str) -> str:
    fut = ", ".join(load()["by_id"][n]["name"] for n in future(chapter)[:3])
    ch = load()["by_id"][chapter]["name"]
    if lang == "Hinglish":
        come = f"Yeh galti **{label(gap)}** se aati hai ({REASONS[reason][lang]})" if gap else f"Yeh **{ch}** ka idea hai"
        verb = "aayegi" if gap else "aayega"            # galti (f) / idea (m)
        go = f"aur aage **{fut}** mein kaam {verb}." if fut else f"aur aage Class 11–12 mein bhi kaam {verb}."
    elif lang == "हिंदी":
        come = f"यह गलती **{label(gap)}** से आती है ({REASONS[reason][lang]})" if gap else f"यह **{ch}** का विचार है"
        verb = "आएगी" if gap else "आएगा"
        go = f"और आगे **{fut}** में काम {verb}।" if fut else f"और आगे कक्षा 11–12 में भी काम {verb}।"
    else:
        come = f"This mistake comes from **{label(gap)}** ({REASONS[reason][lang]})" if gap else f"This is a **{ch}** idea"
        go = f"and getting it right pays off later in **{fut}**." if fut else "and you'll use it again in Class 11–12."
    return f"{come}, {go}"


# ---------------------------------------------------------------- picture
# Notebook palette (matches .streamlit/config.toml): paper, graphite, blue ink, and the
# teacher's red pen, which marks only where the mistake comes from.
PAPER, CARD, HAIR, GRAPHITE, MUTED = "#fbf3dc", "#fffaf0", "#d9c79a", "#2a2418", "#6f6249"
INK, INK_WASH = "#1e3a8a", "#e7edf9"                       # you are here
AMBER, AMBER_LINE, AMBER_WASH = "#8a5200", "#e0a526", "#fdedc8"   # where the gap comes from
GREEN, GREEN_WASH = "#256b2a", "#e2f0df"                   # what it unlocks
STREAM_FILL = {"class9": CARD, "class10": "#f6ecd2", "jee": INK_WASH, "commerce": GREEN_WASH}
FONT = "Mukta, Helvetica, sans-serif"


def _node_text(n: dict) -> str:
    sub = f"Class {n['stream'].removeprefix('class')} · Ch {n['chapter']}" if "chapter" in n else \
        ("JEE · Class 11–12" if n["stream"] == "jee" else "Commerce · Class 11–12")
    return f"{n['name']}\\n{sub}"


def dot(chapter: str | None = None, gap: str | None = None, streams: tuple[str, ...] | None = None,
        focus: bool = False) -> str:
    """Graphviz source.

    With `chapter`: the chapter in blue ink (you are here), the gap source in amber (where
    the mistake comes from), other prerequisites on paper, what it unlocks in green, the
    rest faded. `focus=True` draws only that path, so the few
    nodes that matter are big enough to read. Without `chapter`: the map, by stream.
    """
    data = load()
    streams = streams or tuple(data["streams"])
    before = set(ancestors(chapter)) if chapter else set()
    after = set(descendants(chapter)) if chapter else set()
    lit = before | after | {chapter} if chapter else set()
    keep = {n["id"] for n in data["nodes"] if n["stream"] in streams and (not focus or not chapter or n["id"] in lit)}

    size = 13 if focus else 10
    # focused: top to bottom reads like the journey (Class 9 -> 10 -> 11-12) and stays narrow,
    # so the few nodes that matter are drawn large instead of being shrunk to fit the width
    out = ['digraph roadmap {',
           f'  rankdir={"TB" if focus else "LR"}; nodesep={0.3 if focus else 0.15}; ranksep={0.35 if focus else 0.5}; '
           'bgcolor="transparent";',
           f'  node [shape=box, style="rounded,filled", fontname="{FONT}", fontsize={size}, '
           f'fontcolor="{GRAPHITE}", color="{HAIR}", fillcolor="{CARD}", margin="0.16,0.08"];',
           f'  edge [arrowsize=0.6, color="{MUTED}"];']
    for s in streams:
        members = [n for n in data["nodes"] if n["stream"] == s and n["id"] in keep]
        if not members:
            continue
        out.append(f'  subgraph cluster_{s} {{ label="{data["streams"][s]}"; fontname="{FONT}"; fontsize={size}; '
                   f'fontcolor="{MUTED}"; color="{HAIR}"; style="rounded";')
        for n in members:
            i = n["id"]
            if chapter is None:
                attrs = f'fillcolor="{STREAM_FILL[s]}"'
            elif i == chapter:
                attrs = f'fillcolor="{INK}", fontcolor="white", color="{INK}", penwidth=2'
            elif i == gap:
                attrs = f'fillcolor="{AMBER_WASH}", fontcolor="{AMBER}", color="{AMBER_LINE}", penwidth=2.5'
            elif i in before:
                attrs = f'fillcolor="{CARD}", color="{MUTED}"'
            elif i in after:
                attrs = f'fillcolor="{GREEN_WASH}", fontcolor="{GREEN}", color="{GREEN}", penwidth=1.5'
            else:
                attrs = f'fillcolor="{PAPER}", fontcolor="#c4b58f", color="#eadcb5"'
            out.append(f'    {i} [label="{_node_text(n)}", {attrs}];')
        out.append('  }')
    for a, b in data["edges"]:
        if a in keep and b in keep:
            on = chapter is None or (a in lit and b in lit)
            out.append(f'  {a} -> {b} [color="{MUTED if on else "#eadcb5"}"];')
    out.append('}')
    return "\n".join(out)
