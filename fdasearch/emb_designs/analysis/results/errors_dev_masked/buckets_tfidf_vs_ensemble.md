# Dev error analysis, masked queries: tfidf vs ensemble

Dev queries with a primary predicate. Hit = primary in the top 10. Output of `error_analysis.py buckets --a tfidf --b ensemble`
(run 2026-12-13, CPU). Ranks: 1-100; 101 = not in the top 100.

| subset | both hit | only tfidf | only ensemble | both miss |
|---|---|---|---|---|
| All dev queries with a primary (n=2403) | 1700 (70.7%) | 42 (1.7%) | 164 (6.8%) | 497 (20.7%) |
| Predicate from another company (n=1332) | 799 (60.0%) | 33 (2.5%) | 116 (8.7%) | 384 (28.8%) |

## Bucket profile (predicate from another company)

Shares in %. Columns as in buckets_tfidf_vs_f2llm.md.

| bucket | n | same_product_code | median_same_code_pool | median_query_words | cites_several | tfidf_top1_same_code | ensemble_top1_same_code | median_rank_ensemble |
|---|---|---|---|---|---|---|---|---|
| both hit | 799 | 92.0 | 79.0 | 248.0 | 33.0 | 87.0 | 87.0 | 2.0 |
| only tfidf | 33 | 88.0 | 85.0 | 248.0 | 36.0 | 61.0 | 73.0 | 14.0 |
| only ensemble | 116 | 90.0 | 105.0 | 216.0 | 41.0 | 72.0 | 78.0 | 6.0 |
| both miss | 384 | 80.0 | 141.5 | 220.5 | 52.0 | 67.0 | 70.0 | 41.5 |

## Examples (random, predicate from another company)

### both hit (799)

- K240793 'MSKai' [QIH] -> primary K220497 'CoLumbo' [QIH]; rank tfidf 1, ensemble 2
- K242329 'CT Collaboration Live' [LLZ] -> primary K200179 'Collaboration Live' [LLZ]; rank tfidf 1, ensemble 1
- K232330 'Lancing System' [QRK] -> primary K220475 'Lancet (...); Lancing device (...)' [QRL]; rank tfidf 3, ensemble 10
- K240011 'Lymphedema Compression' [JOW] -> primary K200353 'ManaFlow' [JOW]; rank tfidf 1, ensemble 1
- K242802 'CLUNGENE Fentanyl Home Test Cassette; CLUNGENE Fentanyl Test Cassette' [NGL] -> primary K233417 'AllTest Fentanyl Urine Test Cassette' [NGL]; rank tfidf 5, ensemble 3

### only tfidf (33)

- K242342 'Fetal EchoScan' [POK] -> primary K201555 'EchoGo Pro' [POK]; rank tfidf 5, ensemble 11
- K242308 'Power wheelchair' [ITI] -> primary K230964 'Power Wheelchair (N5909)' [ITI]; rank tfidf 10, ensemble 11
- K232653 'Blue Sky Plan Software, Blue Sky Bio Aligner Z, and Blue Sky Bio Aligner Z FLX' [NXC] -> primary K223518 'iOrtho' [PNN]; rank tfidf 10, ensemble 18
- K240143 'JDZygoma dental implants' [DZE] -> primary K151909 'Noris Medical Zygomatic Dental Implant System' [DZE]; rank tfidf 4, ensemble 12
- K242077 'Pocguide Multi-Drug Test Cup OTC, Pocguide Multi-Drug Test Cup' [NFT] -> primary K182701 'Wondfo T-Cup Multi-Drug Urine Test Cup' [NFT]; rank tfidf 5, ensemble 11

### only ensemble (116)

- K232268 'STERI-OSS Implant System' [DZE] -> primary K121995 'TS FIXTURE SYSTEM' [DZE]; rank tfidf 60, ensemble 1
- K241981 'Change Healthcare Stratus Imaging PACS' [LLZ] -> primary K203249 'Nucleus.io' [LLZ]; rank tfidf 11, ensemble 8
- K233167 'LW Implant System - Abutment' [NHA] -> primary K161689 'OSSTEM Implant System - Abutment' [NHA]; rank tfidf 12, ensemble 6
- K233534 'Viral Transport Medium' [JSM] -> primary K042970 'COPAN UNIVERSAL TRANSPORT MEDIUM (UTM-RT) SYSTEM' [JSM]; rank tfidf 22, ensemble 8
- K240288 'SF Push- in Anchor' [MAI] -> primary K171228 'Fiji Anchor' [MAI]; rank tfidf 15, ensemble 5

### both miss (384)

- K233473 'DEKA LOTUS' [ONF] -> primary K202503 'Chrome' [GEX]; rank tfidf 101, ensemble 101
- K234042 'EFAI Bonesuite XR Bone Age Pro Assessment System (BAP-XR-100)' [QIH] -> primary K200356 'MEDO ARIA' [QIH]; rank tfidf 101, ensemble 101
  - primary text is garbled PDF extraction ("0('2$5,$LVGHVLJQHG...")
- K231405 'Sterile Single Use Electrosurgical Pencil ...' [GEI] -> primary K192542 'Foot Control Electrosurgical Pencil, ...' [GEI]; rank tfidf 90, ensemble 38
  - primary text starts with the FDA form header
- K241055 'Electro Lube NXT' [GEI] -> primary K240155 'Cochlear Osia System' [PFO]; rank tfidf 101, ensemble 101
- K240889 'ARTFX Lumbar PEEK Cages' [MAX] -> primary K152011 'Lucent Intervertebral Body Fusion Device' [MAX]; rank tfidf 101, ensemble 20
