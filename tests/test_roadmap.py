"""Roadmap data and keyword-mapping tests (offline, no API)."""
import json

import pytest

from tutor import roadmap as r

DATA = json.loads(r.ROADMAP_FILE.read_text())
IDS = [n["id"] for n in DATA["nodes"]]


# ---------------------------------------------------------------- the JSON itself
def test_node_ids_are_unique_and_streams_known():
    assert len(IDS) == len(set(IDS))
    assert all(n["stream"] in DATA["streams"] for n in DATA["nodes"])


def test_ncert_rationalised_chapter_counts():
    nine = sorted(n["chapter"] for n in DATA["nodes"] if n["stream"] == "class9")
    ten = sorted(n["chapter"] for n in DATA["nodes"] if n["stream"] == "class10")
    assert nine == list(range(1, 13))       # Class 9: 12 chapters
    assert ten == list(range(1, 15))        # Class 10: 14 chapters


def test_every_edge_points_at_real_nodes():
    for a, b in DATA["edges"]:
        assert a in IDS and b in IDS, (a, b)
        assert a != b


def test_no_orphan_nodes():
    linked = {x for edge in DATA["edges"] for x in edge}
    assert set(IDS) - linked == set()


def test_no_duplicate_edges_and_no_cycles():
    edges = [tuple(e) for e in DATA["edges"]]
    assert len(edges) == len(set(edges))
    for node in IDS:                        # "is needed for" can't loop back on itself
        assert node not in r.descendants(node), node


def test_edges_only_point_forward_in_school():
    order = {"class9": 0, "class10": 1, "jee": 2, "commerce": 2}
    by_id = {n["id"]: n for n in DATA["nodes"]}
    for a, b in DATA["edges"]:
        assert order[by_id[a]["stream"]] <= order[by_id[b]["stream"]], (a, b)


def test_every_class10_chapter_has_a_class9_or_class10_root():
    for n in DATA["nodes"]:
        if n["stream"] == "class10":
            assert r.ancestors(n["id"]) or r.descendants(n["id"]), n["id"]


# ---------------------------------------------------------------- question -> chapter
@pytest.mark.parametrize("question, chapter", [
    ("Find the 20th term of AP 3, 8, 13", "c10_arithmetic_progressions"),
    ("Which term of the arithmetic progression 21, 18, 15 is -81?", "c10_arithmetic_progressions"),
    ("Find the sum of first 22 terms of an AP", "c10_arithmetic_progressions"),
    ("Solve 2x^2 = 6x", "c10_quadratic_equations"),
    ("Solve x² - 5x + 6 = 0", "c10_quadratic_equations"),
    ("Find the discriminant of 2x^2 - 4x + 3 = 0", "c10_quadratic_equations"),
    ("Solve 2x + 3y = 11 and 2x - 4y = -24", "c10_pair_linear_equations"),
    ("Find the zeroes of the polynomial p(x) = x^2 - 3", "c10_quadratic_equations"),
    ("Find the zeroes of p(x) = 6x - 3", "c10_polynomials"),
    ("Find the HCF of 96 and 404", "c10_real_numbers"),
    ("Prove that root 5 is irrational", "c10_real_numbers"),
    ("Find the distance between the points (2, 3) and (4, 1)", "c10_coordinate_geometry"),
    ("If sin A = 3/4, find cos A", "c10_intro_trigonometry"),
    ("The angle of elevation of the top of a tower is 30°. Find its height", "c10_applications_trigonometry"),
    ("Find the area of a sector of angle 60° of a circle of radius 6 cm", "c10_areas_circles"),
    ("Prove that the tangents from an external point are equal", "c10_circles"),
    ("Find the volume of a cone of radius 3 cm", "c10_surface_areas_volumes"),
    ("A die is thrown once. Find the probability of getting a prime number", "c10_probability"),
    ("Find the median of the following frequency distribution", "c10_statistics"),
    ("In triangle ABC, DE || BC. Using basic proportionality, find AD", "c10_triangles"),
])
def test_chapter_keywords(question, chapter):
    assert r.chapter_for(question) == chapter


def test_unknown_question_maps_to_nothing():
    assert r.chapter_for("Write a story about your school") is None


def test_working_is_used_when_the_question_is_vague():
    assert r.chapter_for("Solve the question", ["a20 = a + 19d"]) == "c10_arithmetic_progressions"


# ---------------------------------------------------------------- misconception -> gap source
def test_demo_misconceptions_map_to_their_gap_source():
    assert r.gap_for("c10_quadratic_equations", "divided both sides by x and lost the root x = 0",
                     "lost_solution") == ("c9_polynomials", "zero_product")
    assert r.gap_for("c10_arithmetic_progressions", "used a + nd instead of a + (n-1)d",
                     "wrong_formula") == ("c9_linear_equations", "linear_pattern")


def test_gap_source_is_a_real_prerequisite_for_the_demo_chapters():
    assert "c9_polynomials" in r.ancestors("c10_quadratic_equations")
    assert "c9_linear_equations" in r.ancestors("c10_arithmetic_progressions")


def test_unmatched_misconception_falls_back_to_a_class9_prerequisite():
    gap, why = r.gap_for("c10_intro_trigonometry", "something unusual", "")
    assert gap in r.ancestors("c10_intro_trigonometry") and why == "basics"


def test_futures_are_class_11_12_topics():
    assert r.future("c10_quadratic_equations") == ["jee_quadratic_equations", "jee_complex_numbers"]
    assert {"jee_sequences_series", "com_sequences_financial"} <= set(r.future("c10_arithmetic_progressions"))


@pytest.mark.parametrize("lang", ["English", "Hinglish", "हिंदी"])
def test_sentence_names_where_it_comes_from_and_where_it_goes(lang):
    s = r.sentence(lang, "c10_quadratic_equations", "c9_polynomials", "zero_product")
    assert "Polynomials" in s and "Complex Numbers" in s


def test_dot_marks_chapter_gap_and_future():
    src = r.dot("c10_quadratic_equations", "c9_polynomials")
    assert f'c10_quadratic_equations [label="Quadratic Equations\\nClass 10 · Ch 4", fillcolor="{r.INK}"' in src
    assert f'c9_polynomials [label="Polynomials\\nClass 9 · Ch 2", fillcolor="{r.RED_WASH}", fontcolor="{r.RED_PEN}"' in src
    assert f'jee_complex_numbers [label="Complex Numbers\\nJEE · Class 11–12", fillcolor="{r.INK_WASH}"' in src
    assert f'c9_statistics [label="Statistics\\nClass 9 · Ch 12", fillcolor="{r.PAPER}"' in src   # unrelated: faded


def test_red_pen_only_marks_the_gap():
    src = r.dot("c10_quadratic_equations", "c9_polynomials")
    assert src.count(r.RED_PEN) == 2          # the gap node's text and outline, nothing else
    assert r.RED_PEN not in r.dot("c10_quadratic_equations", None)
    assert r.RED_PEN not in r.dot(streams=("class9", "class10"))


def test_focused_graph_draws_only_the_path():
    src = r.dot("c10_quadratic_equations", "c9_polynomials", focus=True)
    path = {"c10_quadratic_equations", *r.ancestors("c10_quadratic_equations"), *r.descendants("c10_quadratic_equations")}
    drawn = set(__import__("re").findall(r"^    (\w+) \[label=", src, __import__("re").M))
    assert drawn == path
    assert "c9_statistics" not in src and "cluster_commerce" not in src
