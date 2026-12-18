"""Benchmark concept mappers on Synthea source descriptions.

Gold standard: for each distinct Synthea source code, the standard OMOP concept
it maps to through the code-based 'Maps to' relationship (OHDSI vocabulary).
Task: recover that concept from the free-text description alone, among all
1,217 standard non-unit concepts of the vocabulary subset.

Usage: python src/benchmark.py
"""
import json
import pathlib
import time

import numpy as np
import pandas as pd

from mappers import normalize, ExactMapper, FuzzyMapper, TfidfMapper, EmbeddingMapper, HybridMapper
from noise import make_variants

ROOT = pathlib.Path(__file__).resolve().parents[1]
pairs = pd.read_csv(ROOT / "data/synthea_description_pairs.csv")
cand = pd.read_csv(ROOT / "data/candidate_concepts.csv")
names = cand.concept_name.tolist()
pos = {cid: i for i, cid in enumerate(cand.concept_id)}
gold = np.array([pos[c] for c in pairs.target_concept_id])

queries = {"clean": pairs.source_description.tolist()}
variants = [make_variants(t, seed=i) for i, t in enumerate(pairs.source_description)]
for v in variants[0]:
    queries[v] = [d[v] for d in variants]
changed = {v: float(np.mean([a != b for a, b in zip(queries[v], queries["clean"])])) for v in queries}
changed_norm = {v: float(np.mean([normalize(a) != normalize(b) for a, b in zip(queries[v], queries["clean"])]))
                for v in queries}
pd.DataFrame({"clean": queries["clean"], **{v: queries[v] for v in queries if v != "clean"}}).to_csv(
    ROOT / "data/queries_with_variants.csv", index=False)

exact = ExactMapper().fit(names)
tfidf = TfidfMapper().fit(names)
mini = EmbeddingMapper("sentence-transformers/all-MiniLM-L6-v2", "MiniLM-L6 (general)").fit(names)
sap = EmbeddingMapper("cambridgeltl/SapBERT-from-PubMedBERT-fulltext", "SapBERT (biomedical)").fit(names)
mappers = [exact, FuzzyMapper().fit(names), tfidf, mini, sap, HybridMapper(exact, tfidf, sap)]


def metrics(idx, g, n_boot=1000):
    hit = idx == g[:, None]
    rank = np.where(hit.any(1), hit.argmax(1) + 1, 0)
    top1 = hit[:, 0].astype(float)
    rng = np.random.RandomState(0)
    boot = [top1[rng.randint(0, len(top1), len(top1))].mean() for _ in range(n_boot)]
    return {"acc@1": float(top1.mean()), "acc@1_ci95_low": float(np.percentile(boot, 2.5)),
            "acc@1_ci95_high": float(np.percentile(boot, 97.5)), "acc@5": float(hit.any(1).mean()),
            "mrr@5": float(np.where(rank > 0, 1 / np.maximum(rank, 1), 0).mean())}


rows, per_domain, errors = [], [], []
hits = {}
for m in mappers:
    for qset, qs in queries.items():
        t0 = time.time()
        idx, sc = m.topk(qs, 5)
        dt = time.time() - t0
        rows.append({"method": m.name, "query_set": qset, **metrics(idx, gold),
                     "ms_per_query": round(1000 * dt / len(qs), 2)})
        hits[(m.name, qset)] = idx[:, 0] == gold
        if qset == "clean":
            for d in sorted(pairs.target_domain.unique()):
                msk = (pairs.target_domain == d).values
                per_domain.append({"method": m.name, "domain": d, "n": int(msk.sum()), **metrics(idx[msk], gold[msk])})
            if m is mappers[-1]:
                for j in np.where(idx[:, 0] != gold)[0]:
                    errors.append({"query": qs[j], "gold": names[gold[j]],
                                   "predicted": names[idx[j, 0]] if idx[j, 0] >= 0 else None,
                                   "domain": pairs.target_domain[j]})
    print(m.name, [f"{r['query_set']}:{r['acc@1']:.3f}" for r in rows if r["method"] == m.name], flush=True)

res = pd.DataFrame(rows)
out = ROOT / "results"
out.mkdir(exist_ok=True)
res.to_csv(out / "benchmark.csv", index=False)
pd.DataFrame(per_domain).to_csv(out / "benchmark_per_domain.csv", index=False)
pd.DataFrame(errors).to_csv(out / "hybrid_errors_clean.csv", index=False)
# Paired comparisons on the same queries: exact McNemar test and paired
# bootstrap of the top-1 accuracy difference.
from scipy.stats import binomtest
paired = []
for a_name, b_name in [(sap.name, tfidf.name), (mappers[-1].name, sap.name), (mappers[-1].name, tfidf.name),
                       (sap.name, mini.name), (tfidf.name, mini.name)]:
    for qset in queries:
        ha, hb = hits[(a_name, qset)], hits[(b_name, qset)]
        n01, n10 = int((~ha & hb).sum()), int((ha & ~hb).sum())
        p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        rng = np.random.RandomState(0)
        diffs = [(ha[i].mean() - hb[i].mean()) for i in (rng.randint(0, len(ha), len(ha)) for _ in range(2000))]
        paired.append({"a": a_name, "b": b_name, "query_set": qset, "acc1_a_minus_b": float(ha.mean() - hb.mean()),
                       "diff_ci95_low": float(np.percentile(diffs, 2.5)),
                       "diff_ci95_high": float(np.percentile(diffs, 97.5)),
                       "a_right_b_wrong": n10, "a_wrong_b_right": n01, "mcnemar_exact_p": float(p)})
pd.DataFrame(paired).to_csv(out / "paired_tests.csv", index=False)

# Queries without an exact match: the realistic case.
no_exact = exact.topk(queries["clean"], 1)[0][:, 0] < 0
sub = [{"method": m.name, "n": int(no_exact.sum()),
        "acc@1": float(hits[(m.name, "clean")][no_exact].mean())} for m in mappers]
pd.DataFrame(sub).to_csv(out / "no_exact_match_subset.csv", index=False)

json.dump({"n_queries": len(pairs), "n_candidates": len(names),
           "n_distinct_gold_concepts": int(len(set(gold))),
           "share_of_candidates_that_are_gold": float(len(set(gold)) / len(names)),
           "exact_mapper_name_collisions": exact.collisions,
           "share_of_queries_changed_after_normalization": changed_norm,
           "timing_note": "ms_per_query: batched encode + search on CPU, index fitting excluded",
           "exact_string_match_rate": float((pairs.source_description.str.lower() ==
                                             pairs.target_concept_name.str.lower()).mean()),
           "share_of_queries_changed_by_perturbation": changed}, open(out / "dataset_stats.json", "w"), indent=2)
print(res.pivot(index="method", columns="query_set", values="acc@1").round(3).to_string())

# Figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
short = ["Exact", "Fuzzy", "TF-IDF", "MiniLM", "SapBERT", "Hybrid"]
fig, ax = plt.subplots(figsize=(9, 4))
w = 0.15
x = np.arange(len(mappers))
for i, qs in enumerate(queries):
    v = [res[(res.method == m.name) & (res.query_set == qs)]["acc@1"].item() for m in mappers]
    ax.bar(x + (i - 2) * w, v, w, label=qs, edgecolor="black", linewidth=0.5)
ax.set_xticks(x)
ax.set_xticklabels(short)
ax.set_ylabel("top-1 accuracy")
ax.set_ylim(0, 1)
ax.set_title(f"Mapping {len(pairs)} Synthea source descriptions to {len(names):,} standard OMOP concepts", fontsize=10)
ax.legend(fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.32))
fig.tight_layout()
fig.savefig(out / "benchmark_acc1.png", dpi=150)
