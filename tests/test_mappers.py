import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from mappers import normalize, ExactMapper, TfidfMapper  # noqa: E402
from noise import make_variants  # noqa: E402

NAMES = ["Hypertension", "Type 2 diabetes mellitus", "Glucose [Mass/volume] in Blood"]


def test_normalize_strips_semantic_tag_and_case():
    assert normalize("Viral sinusitis (disorder)") == "viral sinusitis"


def test_exact_mapper_hit_and_miss():
    idx, _ = ExactMapper().fit(NAMES).topk(["hypertension (disorder)", "unknown"], 1)
    assert idx[0, 0] == 0 and idx[1, 0] == -1


def test_tfidf_robust_to_typo():
    idx, _ = TfidfMapper().fit(NAMES).topk(["Type 2 diabtes melitus"], 1)
    assert idx[0, 0] == 1


def test_variants_are_deterministic():
    assert make_variants("Chronic kidney disease stage 2", 7) == make_variants("Chronic kidney disease stage 2", 7)


def test_hybrid_puts_exact_match_first():
    from mappers import HybridMapper

    class Fake:
        name = "fake"

        def scores(self, queries):
            import numpy as np
            return np.array([[0.0, 1.0, 0.5]] * len(queries))
    tf = TfidfMapper().fit(NAMES)
    h = HybridMapper(ExactMapper().fit(NAMES), tf, Fake())
    idx, sc = h.topk(["Hypertension"], 3)
    assert idx[0, 0] == 0 and sc[0, 0] == float("inf")


def test_each_perturbation_changes_normalized_text():
    from mappers import normalize
    text = "Chronic kidney disease stage 2 (disorder)"
    v = make_variants(text, 3)
    for name in ("typo", "abbreviation", "punct_removed"):
        assert normalize(v[name]) != normalize(text), name
