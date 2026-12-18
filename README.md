# OMOP concept mapping benchmark: exact match, fuzzy, TF-IDF, embeddings

When source data is converted to the OMOP CDM, each local term has to be mapped to a standard concept (SNOMED, RxNorm, LOINC). Codes make this easy. Free text does not. This project measures how well simple and neural methods recover the correct standard concept from the text alone, and how they hold up when the text is abbreviated, misspelled or truncated.

![Demo](results/demo.png)

## Task and data

- **Queries:** the 512 distinct source descriptions of Synthea codes that have a code-based mapping (for example "Viral sinusitis (disorder)", "Amoxicillin 250 MG Oral Capsule", "Triglycerides").
- **Gold standard:** the standard concept each source code maps to through the OHDSI `Maps to` relationship. The text is never used to build the gold standard.
- **Search space:** all 1,217 standard, non-unit concepts of the OHDSI Eunomia vocabulary subset (Condition, Drug, Measurement, Observation, Procedure, Device). No domain filter.
- **Perturbed queries:** each description is also rewritten by 4 seeded rules (`src/noise.py`): one typo, clinical abbreviations (HTN, Bld, PO tab...), one dropped word, punctuation removed. These rules are synthetic: they test robustness to these rules, not to real free text. After the shared normalisation step (lowercase, SNOMED semantic tag removed), they change 97.9%, 37.5%, 64.3% and 37.9% of the queries respectively; the other queries are identical to the clean ones. Removing punctuation mainly tests the normaliser: without the parentheses, tags such as "(disorder)" are no longer stripped.

The queries come from the companion project [synthea-omop-duckdb](https://github.com/AbdGhni/synthea-omop-duckdb). 61.5% of descriptions are already identical to the concept name, ignoring case.

**An easy search space.** The Eunomia vocabulary is a subset built around Synthea: the 512 queries have 498 distinct gold concepts, so 41% of the 1,217 candidates are a correct answer for some query. In a full vocabulary, the correct concept would hide among millions of distractors. The numbers below are an upper bound, useful to compare methods, not to predict accuracy in production.

## Methods

| Method | Idea |
|---|---|
| Exact | Normalized string equality (lowercase, SNOMED semantic tag removed) |
| Fuzzy | RapidFuzz WRatio |
| TF-IDF | Character 3-5 grams, cosine similarity |
| MiniLM | `all-MiniLM-L6-v2`, a general sentence-embedding model |
| SapBERT | `SapBERT-from-PubMedBERT-fulltext`, trained to align UMLS synonyms |
| Hybrid | Exact match when there is one, otherwise reciprocal rank fusion of TF-IDF and SapBERT |

## Results

Top-1 accuracy on the 512 clean queries (95% bootstrap interval, 1,000 resamples), top-5 accuracy and time per query (`results/benchmark.csv`). Times are batched encoding plus search on a 2-core CPU, index building excluded; they varied by a factor of up to 4 between runs on this shared machine, so read them as orders of magnitude.

| Method | Top-1 | 95% CI | Top-5 | ms / query |
|---|---|---|---|---|
| Exact | 77.9% | 74.2-81.1 | 77.9% | <0.01 |
| Fuzzy | 85.9% | 82.8-88.9 | 89.8% | ~2.5 |
| TF-IDF | 94.5% | 92.4-96.5 | 97.5% | ~0.06 |
| MiniLM | 94.7% | 92.6-96.7 | 98.4% | ~2-16 |
| SapBERT | 95.5% | 93.4-97.3 | 98.6% | ~12-43 |
| Hybrid | 95.3% | 93.4-97.1 | 98.6% | ~12-43 |

Top-1 accuracy on perturbed queries:

| Method | Typo | Abbreviation | Word dropped | Punctuation removed |
|---|---|---|---|---|
| Exact | 0.8% | 43.9% | 29.3% | 44.9% |
| Fuzzy | 84.8% | 75.2% | 83.0% | 84.8% |
| TF-IDF | 93.6% | 92.2% | 92.0% | 94.3% |
| MiniLM | 84.2% | 92.4% | 91.8% | 94.5% |
| SapBERT | 90.8% | 95.1% | 92.2% | 95.5% |
| Hybrid | 92.4% | 93.9% | 92.6% | 95.1% |

**The realistic case: queries without an exact match.** On the 113 clean queries whose text does not match any concept name, top-1 accuracy drops to 75.2% (TF-IDF), 76.1% (MiniLM), 79.6% (SapBERT) and 78.8% (hybrid) (`results/no_exact_match_subset.csv`).

![Benchmark](results/benchmark_acc1.png)

## What the numbers say

Methods are compared on the same queries with an exact McNemar test and a paired bootstrap of the accuracy difference (`results/paired_tests.csv`).

- **On clean text, TF-IDF, MiniLM, SapBERT and the hybrid cannot be separated.** SapBERT vs TF-IDF: +1.0 point (paired 95% CI -1.2 to +3.1; 18 queries right only for SapBERT, 13 only for TF-IDF; p = 0.47). Hybrid vs SapBERT: -0.2 point (p = 1.0). TF-IDF needs no model and is two to three orders of magnitude faster than SapBERT.
- **Exact matching is a safe first pass.** When it finds a concept, it is right every time here (399 of 399), but it misses 22% of queries and collapses with any typo.
- **Typos hurt MiniLM, a general-domain model.** MiniLM falls from 94.7% to 84.2%; TF-IDF beats it by 9.4 points on typos (p < 0.001), and SapBERT, whose WordPiece vocabulary is biomedical, by 6.6 points (p < 0.001). Character n-grams barely move.
- **Abbreviations favour SapBERT**, trained to align biomedical synonyms: +2.9 points over TF-IDF (paired CI +0.4 to +5.5, p = 0.03).
- **The hybrid has the best worst case** (92.4% vs 92.0% for TF-IDF), but its differences with SapBERT and TF-IDF are within noise on every query set.
- **Per domain** (`results/benchmark_per_domain.csv`), SapBERT is best on conditions (98.4%) and drugs (97.7%), while MiniLM (100%), TF-IDF and the hybrid (99.0%) beat it on procedures (SapBERT 94.8%). Measurements are hardest for every method (SapBERT 90.6%). This suggests routing by domain rather than one model for everything, although the per-domain intervals overlap.

The 24 hybrid errors on clean queries (`results/hybrid_errors_clean.csv`) fall mainly into these groups:
1. **Underspecified lab names:** "Glucose", "Sodium", "Creatinine", "Urea Nitrogen" have several LOINC concepts that differ by specimen (blood vs serum or plasma). Text alone cannot decide; the source system's specimen or unit is needed.
2. **Brand-name packs:** "Yaz 28 Day Pack" maps to a long clinical-drug name in which the brand appears only at the end, in brackets, so the hybrid matched another pack (Camila). Two other packs (Ortho Tri-Cyclen, Trinessa) map to concepts whose names in the subset are truncated with "..." and identical: no text method can tell them apart (the exact mapper counts 1 such name collision among the candidates).
3. **Synonyms without word overlap:** "Stroke" maps to "Cerebrovascular accident", "Second degree burn" to "Partial thickness burn".
4. **Errors in the gold standard itself:** in the Synthea source, RxNorm code 833036 is described as "Captopril 25 MG Oral Tablet", but this code is an acetaminophen/hydrocodone tablet (checked on RxNav); "Fetus with unknown complication" is coded with the SNOMED concept for complete miscarriage. A benchmark built from codes inherits such description/code mismatches.
5. **Other:** a lab mapped to a related test in the wrong domain ("Triglycerides" to "Hypertriglyceridemia"), a name missing its strength ("Acetaminophen/Hydrocodone"), close LOINC variants (HER2 by FISH vs by immune stain, odour vs appearance of urine), a panel name and an EEG procedure.

## Limitations

- The search space is small (1,217 concepts, 41% of them gold targets). A full vocabulary (millions of concepts, many near-duplicates) is much harder: the absolute numbers would drop, and the ranking of methods could change. On public entity-linking benchmarks with real clinical text, SapBERT's reported accuracy is far lower than here.
- The queries are fairly clean, English, and many are close to the concept name. Real source terms (French hospital labels, free-text drug names) would need a separate evaluation set validated by hand.
- No method uses the domain, the unit or the specimen, which would fix most of the lab errors. The demo has a domain filter; the benchmark does not use it.
- No large language model or RAG step is tested here.

## Run it

```bash
pip install -r requirements.txt
python src/benchmark.py        # about 5 minutes on CPU (downloads the 2 embedding models); also writes the figure
pytest -q tests
python demo/app.py             # demo on http://localhost:7862
```

`data/` already contains the queries and the candidate concepts. To rebuild them, run the ETL of [synthea-omop-duckdb](https://github.com/AbdGhni/synthea-omop-duckdb), then `python src/build_dataset.py --db path/to/omop.duckdb`.

Colab: `notebooks/concept_mapping_colab.ipynb`. `results/demo.png` is a screenshot of `demo/app.py`.

## Sources

- Synthea sample data (synthetic patients): https://synthetichealth.github.io/synthea-sample-data/
- OHDSI Eunomia vocabulary subset: https://github.com/OHDSI/EunomiaDatasets (Apache-2.0)
- Liu et al., 2021. Self-Alignment Pretraining for Biomedical Entity Representations (SapBERT). NAACL.
- Related work: Lettuce (OMOP concept mapping with LLM and RAG), arXiv 2410.09076.

## Author

Abdullah Ghani, Data & AI engineering student at ECE Paris, apprentice Data & AI engineer at Danone Research.
