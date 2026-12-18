"""Seeded, rule-based perturbations of source descriptions, to mimic how terms
look in real source systems. They are synthetic: results on them measure
robustness to these specific rules, not to real-world free text."""
import random
import re

ABBREV = [
    (r"\bOral Tablet\b", "PO tab"), (r"\bOral Capsule\b", "PO caps"),
    (r"\bInjectable Solution\b", "inj soln"), (r"\bExtended Release\b", "ER"),
    (r"\bHydrochloride\b", "HCl"), (r"\bMG\b", "mg"), (r"\bML\b", "mL"),
    (r"\bBlood\b", "Bld"), (r"\bSerum or Plasma\b", "Ser/Plas"), (r"\bUrine\b", "Ur"),
    (r"\bHypertension\b", "HTN"), (r"\bDiabetes mellitus\b", "DM"), (r"\bdiabetes\b", "DM"),
    (r"\bChronic\b", "chr"), (r"\bAcute\b", "ac"), (r"\bfracture\b", "fx"),
    (r"\bHemoglobin\b", "Hgb"), (r"\bvolume\b", "vol"), (r"\bpressure\b", "press"),
    (r"\bdisorder\b", "dis"), (r"\bhistory\b", "hx"), (r"\bassessment\b", "assess"),
    (r"\beducation\b", "educ"), (r"\btherapy\b", "tx"), (r"\bsyndrome\b", "synd"),
]


def typo(s, rng):
    words = s.split()
    cands = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
    if not cands:
        return s
    i = rng.choice(cands)
    w = list(words[i])
    j = rng.randrange(1, len(w) - 1)
    op = rng.choice(["swap", "drop", "dup"])
    if op == "swap" and w[j] == w[j + 1]:
        op = "drop"  # swapping two identical letters would change nothing
    if op == "swap":
        w[j], w[j + 1] = w[j + 1], w[j]
    elif op == "drop":
        del w[j]
    else:
        w.insert(j, w[j])
    words[i] = "".join(w)
    return " ".join(words)


def abbreviate(s, rng):
    out = s
    for pat, rep in ABBREV:
        out = re.sub(pat, rep, out, flags=re.I)
    return out


def drop_word(s, rng):
    words = s.split()
    if len(words) < 4:
        return s
    i = rng.randrange(1, len(words))
    return " ".join(words[:i] + words[i + 1:])


def lower_nopunct(s, rng):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


# "punct_removed": lowercasing is a no-op after normalize(); removing the
# parentheses also defeats the SNOMED semantic-tag stripping, which is what
# this variant actually tests.
PERTURBATIONS = {"typo": typo, "abbreviation": abbreviate, "word_drop": drop_word,
                 "punct_removed": lower_nopunct}


def make_variants(text, seed):
    rng = random.Random(seed)
    return {name: f(text, rng) for name, f in PERTURBATIONS.items()}
