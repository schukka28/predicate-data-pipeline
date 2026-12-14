# Dev error analysis, masked queries: EmbeddingGemma-ft vs TF-IDF and vs F2LLM-ft

Output of `error_analysis.py buckets --extra gemma=ranks_gemma.csv` (run 2026-12-14, CPU). Dev queries with a primary;
hit = primary in the top 10. Ranks 1-100; 101 = not in the top 100. Model: gs://coms4705-510k-data-515500/models/embeddinggemma-300m-510k-ft/final/
(Keyvan, PR #8), max_seq_length 1024.

## TF-IDF vs Gemma

| subset | both hit | only tfidf | only gemma | both miss |
|---|---|---|---|---|
| All dev queries with a primary (n=2403) | 1523 (63.4%) | 219 (9.1%) | 200 (8.3%) | 461 (19.2%) |
| Predicate from another company (n=1332) | 687 (51.6%) | 145 (10.9%) | 149 (11.2%) | 351 (26.4%) |

Profile (predicate from another company):

| bucket | n | same_product_code | median_same_code_pool | median_query_words | cites_several | tfidf_top1_same_code | median_rank_ensemble |
|---|---|---|---|---|---|---|---|
| both hit | 687 | 93.0 | 63.0 | 246.0 | 28.0 | 88.0 | 1.0 |
| only tfidf | 145 | 85.0 | 157.0 | 263.0 | 53.0 | 76.0 | 5.0 |
| only gemma | 149 | 88.0 | 115.0 | 214.0 | 37.0 | 72.0 | 10.0 |
| both miss | 351 | 80.0 | 137.0 | 223.0 | 55.0 | 66.0 | 42.0 |

Examples (random, predicate from another company):

- only tfidf: K241892 'Cortera Spinal Fixation System' -> K221403 'Cortera Spinal Fixation System' (tfidf 1, gemma 24); K233152 'GENIOVA aligners' -> K202792 'BRIUS Clear Aligners' (tfidf 1, gemma 18); K241000 ATTUNE Revision Knee -> K160700 (tfidf 7, gemma 21). Indications copied nearly word for word.
- only gemma: K241069 'iLoop Interventional Coil 0.55T' -> K203443 'MAGNETOM Vida, ...' [other code] (tfidf 84, gemma 6); K232805 'Kronos Electrocautery Device' -> K121441 'CAUTERY; LOW TEMPERATURE' [other code] (tfidf 101, gemma 3); K240992 'eMVFit' -> K201285 'InMode Evolve' (tfidf 39, gemma 5); K231405 electrosurgical pencil -> K192542 (primary text is an FDA form header; tfidf 90, gemma 6); K242212 Nemoto syringe -> K051799 (tfidf 31, gemma 3).
- both miss: K241029 'SpineUs System' -> K231966 'LOGIQ E10' [other code; primary text is a technology fragment]; K231648 'Muscle Stimulator' -> K143268 (primary text is only a form header; gemma 37); K243085 IPL hair removal -> K230739 (crowded code, gemma 39).

## F2LLM vs Gemma

| subset | both hit | only f2llm | only gemma | both miss |
|---|---|---|---|---|
| All dev queries with a primary (n=2403) | 1538 (64.0%) | 152 (6.3%) | 185 (7.7%) | 528 (22.0%) |
| Predicate from another company (n=1332) | 706 (53.0%) | 110 (8.3%) | 130 (9.8%) | 386 (29.0%) |
