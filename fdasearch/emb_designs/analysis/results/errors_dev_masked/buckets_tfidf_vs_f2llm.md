# Dev error analysis, masked queries: tfidf vs f2llm

Dev queries with a primary predicate. Hit = primary in the top 10. Output of `error_analysis.py buckets --a tfidf --b f2llm --examples 8`
(run 2026-12-13, CPU). Ranks: 1-100; 101 = not in the top 100.

| subset | both hit | only tfidf | only f2llm | both miss |
|---|---|---|---|---|
| All dev queries with a primary (n=2403) | 1485 (61.8%) | 257 (10.7%) | 205 (8.5%) | 456 (19.0%) |
| Predicate from another company (n=1332) | 670 (50.3%) | 162 (12.2%) | 146 (11.0%) | 354 (26.6%) |

## Bucket profile (predicate from another company)

Shares in %. same_product_code: primary has the subject's product code. median_same_code_pool: earlier devices under the subject's code. cites_several: subject cites more than one predicate. *_top1_same_code: that method's first result has the subject's product code.

| bucket | n | same_product_code | median_same_code_pool | median_query_words | cites_several | tfidf_top1_same_code | f2llm_top1_same_code | median_rank_ensemble |
|---|---|---|---|---|---|---|---|---|
| both hit | 670 | 93.0 | 66.0 | 247.0 | 29.0 | 89.0 | 84.0 | 1.0 |
| only tfidf | 162 | 88.0 | 111.0 | 255.5 | 50.0 | 76.0 | 69.0 | 5.0 |
| only f2llm | 146 | 87.0 | 103.0 | 219.0 | 40.0 | 69.0 | 80.0 | 8.0 |
| both miss | 354 | 80.0 | 141.5 | 219.5 | 54.0 | 68.0 | 63.0 | 46.0 |

## Examples (random, predicate from another company)

### both hit (670)

- K232328 'Insignis Syringe Infusion System' [FPA] -> primary K200176 'FREEDOM Integrated Syringe Infusion System' [FRN]; rank tfidf 3, f2llm 6, ensemble 4
- K233577 'Sleepio' [QVO] -> primary K191716 'Somryst' [QVO]; rank tfidf 1, f2llm 1, ensemble 1
- K243033 'dS Wrist coil 8ch 1.5T' [MOS] -> primary K222325 '8ch Wrist Coil' [MOS]; rank tfidf 4, f2llm 5, ensemble 3
- K242913 'Jasmate Toothpaste' [LBH] -> primary K200077 'BioMin Restore Plus' [LBH]; rank tfidf 1, f2llm 1, ensemble 1
- K240253 'Reach Needle' [BSP] -> primary K163435 'Entellus Medical Reinforced Anesthesia Needle' [BSP]; rank tfidf 1, f2llm 1, ensemble 1
- K234064 'Medline ReNewal Reprocessed Siemens ACUSON AcuNav 8F Ultrasound Catheter' [OWQ] -> primary K170263 'AcuNav Diagnostic Ultrasound Catheter 8F,10F' [OBJ]; rank tfidf 1, f2llm 1, ensemble 1
- K240438 'CDB Hospital Sterilization Wrap' [FRG] -> primary K171533 'Reliance Solo Sterilization Wrap, Reliance Tandem Sterilization Wrap' [FRG]; rank tfidf 1, f2llm 1, ensemble 1
- K240235 'OmniTrans Transport System' [JSM] -> primary K042970 'COPAN UNIVERSAL TRANSPORT MEDIUM (UTM-RT) SYSTEM' [JSM]; rank tfidf 7, f2llm 4, ensemble 3

### only tfidf (162)

- K212969 'Liposaver' [QPB] -> primary K190551 'VASERlipo System' [QPB]; rank tfidf 1, f2llm 44, ensemble 4
  - query: "[DEVICE]™ is intended for the fragmentation and emulsification of subcutaneous fatty tissues for aesthetic body contouring..."
  - primary: "The VASERlipo System is intended for the fragmentation and emulsification of subcutaneous fatty tissues for aesthetic body contouring..."
- K240383 'Highness Implant System' [DZE] -> primary K182448 'AnyRidge Octa 1 Implant System' [DZE]; rank tfidf 6, f2llm 12, ensemble 5
- K240658 '1060nm laser body slimming machine' [PKT] -> primary K201731 'Diode Laser Body Sculpture System' [PKT]; rank tfidf 2, f2llm 22, ensemble 5
  - query and primary share the sentence "intended for non-invasive lipolysis of the abdomen, flanks, back, and thighs in individuals with a Body Mass Index (BMI) of 30 or less"
- K242796 'CryoGlow (FW3XXXX)' [OHS] -> primary K230293 'TheraFace Mask' [OHS]; rank tfidf 1, f2llm 16, ensemble 2
- K242195 'Gemini Cervical Fusion Cage System' [ODP] -> primary K153373 'CORNERSTONE PSR Cervical Fusion System, ...' [ODP]; rank tfidf 9, f2llm 19, ensemble 7
- K234059 'Forma Medical Optimal Plating System' [HRS] -> primary K180554 'ANTHEM Fracture System' [HRS]; rank tfidf 2, f2llm 101, ensemble 5
- K231834 'VSP PEEK Cranial Implant' [GWO] -> primary K182711 'Customized Craniofacial Implant (CCI), Customized Skull Implant (CSI)' [GWO]; rank tfidf 7, f2llm 37, ensemble 13
- K232238 'Goyo Mouthpiece S' [OBR] -> primary K133423 'REST ASSURED EXTRA COMFORT NITE PROTECTOR' [OBR]; rank tfidf 10, f2llm 31, ensemble 23

### only f2llm (146)

- K240838 'Spectrum Spine Cervical Cage System' [ODP] -> primary K211258 'Endoskeleton TC Interbody System, ...' [MAX]; rank tfidf 16, f2llm 5, ensemble 4
- K233935 'DigiLine Direct Print Aligner System' [NXC] -> primary K223355 'Tera Harz Clear' [NXC]; rank tfidf 35, f2llm 2, ensemble 3
- K241836 'Kem Medical Lead-free Chemical Indicators for Steam Sterilization' [JOJ] -> primary K101528 '3M COMPLY LEAD FREE PROCESS INDICATORS FOR STEAM' [JOJ]; rank tfidf 56, f2llm 4, ensemble 14
  - query text is a comparison table: "Process indicator for steam sterilization ... Same Product Code JOJ JOJ Same Regulation 21 CFR 880.2800 ..."
- K232990 'ATOMIC Nitinol Fixation System' [JDR] -> primary K142292 'Speed, Speed Shift, Speed Titan, Speed Arc' [JDR]; rank tfidf 13, f2llm 9, ensemble 8
- K231288 'Vyvo' [DQA] -> primary K181006 'BB-613 Watch Oximeter' [DQA]; rank tfidf 12, f2llm 1, ensemble 3
- K241472 'Icona Hip Stem' [MEH] -> primary K150862 'DePuy Actis Duofox Hip Prosthesis' [MEH]; rank tfidf 101, f2llm 2, ensemble 9
- K240854 'Accelerate Arc System' [QNJ] -> primary K193419 'MBT Sepsityper' [QNJ]; rank tfidf 95, f2llm 7, ensemble 13
  - primary text starts with the FDA clearance letter ("U.S. Food & Drug Administration 10903 New Hampshire Avenue ...")
- K234076 'iCare ALTIUS CW' [NFJ] -> primary K213527 'FORUM' [NFJ]; rank tfidf 101, f2llm 6, ensemble 12
  - query text starts with the FDA form header ("Form Approved: OMB No. 0910-0120 ...")

### both miss (354)

- K233134 'I.T.S. INS Proximal Femur Nail' [HSB] -> primary K200869 'Gamma3 System' [HSB]; rank tfidf 88, f2llm 99, ensemble 99
- K240385 'VINT' [LLZ] -> primary K172803 'Infinitt PACS 7.0' [LLZ]; rank tfidf 101, f2llm 101, ensemble 101
- K233119 '8MP Color LCD Displays C811W, C811WT, PA27 and PA27T' [PZZ] -> primary K232202 'Aperio GT 450 DX' [PSY]; rank tfidf 26, f2llm 21, ensemble 21
- K240463 'Slow Wave DS8 (SWDS802)' [MQC] -> primary K160477 'The Luco Hybrid OSA Appliance' [OCO]; rank tfidf 101, f2llm 101, ensemble 101
  - primary text is only the FDA form header ("Form Approved: OMB No. 0910-0120 ... 510(k) Number (if known)")
- K232466 'Electric Breast Pump, model: YM-8166' [HGX] -> primary K232499 'IPL Hair Removal Device (LS-T106, LS-T107, LS-T108)' [OHT]; rank tfidf 101, f2llm 101, ensemble 101
- K232692 'Powered Mobility Scooter' [INI] -> primary K220227 'Auto Folding Scooter, S21F' [INI]; rank tfidf 82, f2llm 40, ensemble 55
- K240292 'Transcutaneous Electrical Nerve Stimulator (9029SCM)' [NUH] -> primary K191982 'Low-Frequency Multi-function Physiotherapy Instrument (...)' [NUH]; rank tfidf 21, f2llm 101, ensemble 28
- K211815 'LifeScale Gram Negative Kit (LSGN) with the LifeScale AST System' [SAN] -> primary K192665 'Accelerate Pheno System, Accelerate PhenoTest BC Kit' [PRH]; rank tfidf 28, f2llm 21, ensemble 21
