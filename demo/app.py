"""Gradio demo: type a clinical term, get the top-5 standard OMOP concepts from
three mappers (TF-IDF, SapBERT, hybrid).

Run from the repository root: python demo/app.py
"""
import pathlib
import sys

import gradio as gr
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mappers import ExactMapper, TfidfMapper, EmbeddingMapper, HybridMapper  # noqa: E402

cand = pd.read_csv(ROOT / "data/candidate_concepts.csv")
names = cand.concept_name.tolist()
exact = ExactMapper().fit(names)
tfidf = TfidfMapper().fit(names)
sap = EmbeddingMapper("cambridgeltl/SapBERT-from-PubMedBERT-fulltext", "SapBERT").fit(names)
hybrid = HybridMapper(exact, tfidf, sap)
MAPPERS = {"Hybrid (exact, then TF-IDF + SapBERT)": hybrid, "SapBERT (biomedical embeddings)": sap,
           "TF-IDF (character n-grams)": tfidf}


def search(term, domain):
    if not term.strip():
        return [pd.DataFrame()] * len(MAPPERS)
    outs = []
    for m in MAPPERS.values():
        idx, sc = m.topk([term], 50)
        rows = [cand.iloc[i] for i in idx[0] if i >= 0]
        df = pd.DataFrame(rows)[["concept_id", "concept_name", "domain_id", "vocabulary_id"]]
        if domain != "Any":
            df = df[df.domain_id == domain]
        outs.append(df.head(5).reset_index(drop=True))
    return outs


with gr.Blocks(title="OMOP concept mapping") as app:
    gr.Markdown("# Map a clinical term to a standard OMOP concept\n"
                "Search space: 1,217 standard concepts of the OHDSI Eunomia vocabulary subset "
                "(SNOMED, RxNorm, LOINC). A small subset: many real concepts are missing.")
    with gr.Row():
        term = gr.Textbox(label="Source term", value="chr kidney dis stage 2")
        domain = gr.Dropdown(["Any", "Condition", "Drug", "Measurement", "Observation", "Procedure"],
                             value="Any", label="Domain filter")
    btn = gr.Button("Map")
    tables = [gr.Dataframe(label=name) for name in MAPPERS]
    gr.Examples([["HTN"], ["Hgb in Bld"], ["amoxicilin 500 mg PO caps"], ["Stroke"], ["Glucose"]], inputs=term)
    btn.click(search, [term, domain], tables)
    term.submit(search, [term, domain], tables)

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7862)
