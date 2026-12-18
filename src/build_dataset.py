"""Rebuild data/*.csv from an OMOP database produced by
https://github.com/AbdGhni/synthea-omop-duckdb (run its ETL first).

Usage: python src/build_dataset.py --db ../synthea-omop-duckdb/omop.duckdb
"""
import argparse
import pathlib

import duckdb

ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--db", default="../synthea-omop-duckdb/omop.duckdb")
a = ap.parse_args()
c = duckdb.connect(a.db, read_only=True)
c.sql("""SELECT s.src_table, s.vocabulary_id AS source_vocabulary, s.code AS source_code,
                s.DESCRIPTION AS source_description, s.concept_id AS target_concept_id,
                k.concept_name AS target_concept_name, k.domain_id AS target_domain, count(*) AS n_records
         FROM cdm.stem s JOIN vocab.concept k ON k.concept_id = s.concept_id
         WHERE s.concept_id <> 0 GROUP BY ALL ORDER BY src_table, source_code""").df() \
    .to_csv(ROOT / "data/synthea_description_pairs.csv", index=False)
c.sql("""SELECT concept_id, concept_name, domain_id, vocabulary_id, concept_class_id FROM vocab.concept
         WHERE standard_concept = 'S' AND domain_id NOT IN ('Unit', 'Visit', 'Ethnicity')""").df() \
    .to_csv(ROOT / "data/candidate_concepts.csv", index=False)
print("written data/synthea_description_pairs.csv and data/candidate_concepts.csv")
