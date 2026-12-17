---
tags:
- sentence-transformers
- sentence-similarity
- feature-extraction
- dense
- generated_from_trainer
- dataset_size:22633
- loss:MultipleNegativesRankingLoss
base_model: BAAI/bge-base-en-v1.5
widget:
- source_sentence: rainbow LS Block rainbowTM LS Block can be used for manufacturing
    Crown, Veneer, Inlay and Onlay.
  sentences:
  - MicroScan Dried Gram Negative MIC/Combo Panels with Ciprofloxacin (Cp) (0.004
    - 8µg/mL) To determine antimicrobial agent susceptibility
  - IPS E.MAX CAD/IPS E.MAX ZIRCAD ko O 1'7o C-
  - DACRYOCATH The lacrimal duct catheter is intended for use during dilation of the
    obstructed nasolacrimal duct.
- source_sentence: 'GENESIS II Form Approved: OMB No. 0910-0120 Expiration Date: January
    31, 2017 See PRA Statement below.'
  sentences:
  - E.G. SCAN II ESPHAGOSCOPE SYSTEM The E.G. Scan"" 11 Esophagoscope System is intended
    for use in endoscopic access and examination of the larynx, esophagus and gastroesophageal
    junction.
  - ReUnion Reversible Fracture System (RFX), ReUnion Reverse Shoulder Arthroplasty
    System (RSA), ReUnion Total Shoulder Arthroplasty System (TSA) The ReUnion TSA
    System is intended for shoulder arthroplasty.
  - GENESIS Dornier Genesis is an image intensified, fluoroscopic x-ray
- source_sentence: 'IPS e.max One -Missing tooth structure in anterior and posterior
    teeth Types of restorations: - Veneers - Inlays - Onlays (e.g.'
  sentences:
  - LVivo Seamless LVivo platform is intended for non-invasive processing of ultrasound
    images to detect, measure, and calculate relevant medical parameters of structures
    and function of patients with suspected disease
  - IPS E.MAX CAD/IPS E.MAX ZIRCAD ko O 1'7o C-
  - QUANTA DIODE LASER SYSTEM IThe Quanta System QUANTA Diode Laser Family,
- source_sentence: 'Stryker Facial iD Plating System Table 5- 1: Comparison Of Intended
    Use/Indications For Use.'
  sentences:
  - 'Stryker Facial iD Plating System TABLE 1: COMPARISON OF INDICATIONS FOR USE Subject
    Device'
  - IPS E.MAX CAD/IPS E.MAX ZIRCAD ko O 1'7o C-
  - PERFRACTION Model 1215 PerFRACTION is intended to allow for the detection of errors
    that can occur in the delivery of a patient’s radiation therapy treatment. PerFRACTION
    allows for the comparison of the cumulative exit image(s) for one treatment fraction
    to the cumulative exit image(s) for another treatment fraction, thus providing
    a consistency check on the delivery of the treatment fraction.
- source_sentence: ME The me is an over-the counter device intended for the removal
    of unwanted hair. 26 Pdc ) 04
  sentences:
  - ME HAIR2GO The ma is an over-the counter device intended for the removal of unwanted
    hair.
  - PROTEXIS LATEX BASIC STERILE LATEX POWDER-FREE SURGICAL GLOVE WITH PROTEIN CONTENT
    LABEL CLAIM OF 50 UG/DM OR LESS This powder-free Surgeon's glove is a disposable
    device made of natural rubber intended to be worn by operating room personnel
    to protect a surgical wvound from contamination. Cardinal Health, Inc.
  - IDENTIFY IDENTIFY is intended for patient and accessory identification, positioning
    and tracking for imaging and radiation therapy treatments. Identify is used for
    patient-setup, guidance and to monitor a patient before and during radiation treatment.
    The system consists of cameras, software, PC workstations, RFID kit, Interlock
    unit, calibration tools, Palm scan unit, RFID tags and optical markers, network
    components and cabling and handheld controllers.
pipeline_tag: sentence-similarity
library_name: sentence-transformers
---

# SentenceTransformer based on BAAI/bge-base-en-v1.5

This is a [sentence-transformers](https://www.SBERT.net) model finetuned from [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5). It maps inputs to a 768-dimensional dense vector space and can be used for semantic textual similarity, semantic search, paraphrase mining, classification, clustering, and more.

## Model Details

### Model Description
- **Model Type:** Sentence Transformer
- **Base model:** [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) <!-- at revision a5beb1e3e68b9ab74eb54cfd186867f64f240e1a -->
- **Maximum Sequence Length:** 512 tokens
- **Output Dimensionality:** 768 dimensions
- **Similarity Function:** Cosine Similarity
- **Supported Modality:** Text
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/huggingface/sentence-transformers)
- **Hugging Face:** [Sentence Transformers on Hugging Face](https://huggingface.co/models?library=sentence-transformers)

### Full Model Architecture

```
SentenceTransformer(
  (0): Transformer({'transformer_task': 'feature-extraction', 'modality_config': {'text': {'method': 'forward', 'method_output_name': 'last_hidden_state'}}, 'module_output_name': 'token_embeddings', 'architecture': 'BertModel'})
  (1): Pooling({'embedding_dimension': 768, 'pooling_mode': 'cls', 'include_prompt': True})
  (2): Normalize({'module_input_name': 'sentence_embedding', 'module_output_name': 'sentence_embedding'})
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```
Then you can load this model and run inference.
```python
from sentence_transformers import SentenceTransformer

# Download from the 🤗 Hub
model = SentenceTransformer("sentence_transformers_model_id")
# Run inference
sentences = [
    'ME The me is an over-the counter device intended for the removal of unwanted hair. 26 Pdc ) 04',
    'ME HAIR2GO The ma is an over-the counter device intended for the removal of unwanted hair.',
    'IDENTIFY IDENTIFY is intended for patient and accessory identification, positioning and tracking for imaging and radiation therapy treatments. Identify is used for patient-setup, guidance and to monitor a patient before and during radiation treatment. The system consists of cameras, software, PC workstations, RFID kit, Interlock unit, calibration tools, Palm scan unit, RFID tags and optical markers, network components and cabling and handheld controllers.',
]
embeddings = model.encode(sentences)
print(embeddings.shape)
# [3, 768]

# Get the similarity scores for the embeddings
similarities = model.similarity(embeddings, embeddings)
print(similarities)
# tensor([[1.0000, 0.8918, 0.1896],
#         [0.8918, 1.0000, 0.1527],
#         [0.1896, 0.1527, 1.0000]])
```

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 22,633 training samples
* Columns: <code>anchor</code> and <code>positive</code>
* Approximate statistics based on the first 100 samples:
  |          | anchor                                                                               | positive                                                                            |
  |:---------|:-------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------|
  | type     | string                                                                               | string                                                                              |
  | modality | text                                                                                 | text                                                                                |
  | details  | <ul><li>min: 34 tokens</li><li>mean: 315.71 tokens</li><li>max: 512 tokens</li></ul> | <ul><li>min: 9 tokens</li><li>mean: 325.82 tokens</li><li>max: 512 tokens</li></ul> |
* Samples:
  | anchor                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | positive                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
  |:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
  | <code>UNO NARROW IMPLANT The UNO Narrow Implant is indicated for use in surgical and restorative applications for placement in the mandibular central, lateral incisor and maxillary lateral incisor regions of partially edentulous jaws where the horizontal space is limited by adjacent teeth and roots, to provide support for prosthetic devices such as artificial teeth, in 5 10 (k) - - UNO Narrow Implant Section E - Page 2 of 4 order to restore the patient chewing function. Mandibular central and lateral incisors must be splinted if using two or more 03.0 nun implants adjacent to one another. The UNO Narrow Implant is indicated for immediate implantation in extraction sites or implantation in partially healed or completely healed alveolar ridge situations. When a one stage surgical procedure is applied, the implant may be immediately loaded when good primary stability is achieved and the fuinctional load is appropriate. The UNO Narrow Implant is a self tapping, root-form, two piece screw type de...</code> | <code>OSSEOSPEED NARROW OsseoSpeedTm Narrow is intended to be used to replace missing masticatory functional units (teeth) in single or multiple unit applications within the mandible or maxilla. The device may be used equally well in a single-stage or two-stage surgical procedure. It is indicated for immediate implantation in extraction sites or implantation in partially healed or completely healed alveolar ridge situations. When a one-stage surgical approach is applied, the implant 5 10(k) Summary OsseoSpeedTM Narrow may be immediately loaded when good primary stability is achieved and the functional load is appropriate. The OsseoSpeed Narrow product line shall be used only to replace maxillary lateral incisors and mandibular lateral and central incisors. The fluoride-modified surface, though having a fluoride ion level far below that needed for caries prevention in teeth, provides a favorable substrate for bone attachment and osseointegration. OsseoSpeed Narrow is especially indicated for ...</code> |
  | <code>PICA CATHETER The PICATM Catheter is indicated for the introduction of interventional devices into the peripheral and neuro vasculature. The PICA Catheter is a variable stiffness catheter with an outer diameter of 0.056in, has a catheter shalt reinforced with a stainless steel coil, and has a radiopaque markerband on the distal end. It is available with an inner diameter of 0.04l1in and in various lengths. The PICA Catheter has a PTFE-lined lumen, which is coil re-enforced, flexible, and hydrophilically coated. The PICA Catheter is inserted through a guide catheter or vascular sheath, provides access to the target site and once in place, provides a reinforcing conduit for other intravascular devices. The device is provided sterile and includes a rotating hemnostasis valve and tip shaping mandrel. The PICA Catheter will be available in various configurations to allow physician ease of device tracking to the target site</code>                                                                         | <code>PENUMBRA SYSTEM (PENNUMBRA REPERFUSION CATHETER 054), MODEL PSC054; (PENUMBRA SEPARATOR 054), MODEL PSS054 The Penumbra System is intended for use in the revascularization of patients with acute ischemic stroke secondary to intracranial large vessel occlusive disease (in the internal carotid, middle cerebral - MI and M2 segments, basilar, and vertebral arteries) within 8 hours of symptom onset. The Penumbra SystemT M consists of three devices that work as a system to remove thrombus including the Penumbra Reperfusion Catheter, Penumbra Separator and Aspiration Tubing. The Penumbra System is used with the Penumbra Aspiration Pump. Penumbra@</code>                                                                                                                                                                                                                                                                                                                                                                     |
  | <code>SBI FOOT AND ANKLE CANNULATED SCREW SYSTEM, MODEL 100-0061 The SBi Foot and Ankle Cannulated Screw System is indicated for fixation of small and long bones, such as femoral neck fractures; slipped capitol femoral epiphysis; tibial plateau fractures; ankle arthrodesis;, pediatric fernur fractures; intercondylar femur fractures; sacroiliac joint disruptions; and subtalar arthrodesis. The system is not intended for spinal use. Prescription Use 'd AND/OR Over-The'Counter Use ____ (Part 21 CFR 801 Subpart D) (21 CFR 807 Subpart C) (PLEASE DO NOT WRITE BELOW THIS LINE-CONTINUE ON ANOTHER PAGE IF NEEDED) Concurrence of CDRH, Office of Device Evaluation (ODE) Page I of 1 5I o 0kNumber</code>                                                                                                                                                                                                                                                                                                                               | <code>SYNTHES 6.5 MM CANNULATED SCREW Synthes 6.5 mm Cannulated Screw is intended for fracture fixation of large bones and large bone fragments, such as femoral neck fractures; slipped capital femoral epiphyses; an adjunct to DHS in basilar neck fractures; tibial plateau fractures; ankle arthrodeses; pediatric femoral neck fractures; intercondylar femur fractures; SI joint disruptions; and subtalar arthrodeses. Stainless steel and titanium alloy Materials: 6.5 mm Cannulated Screw DEPARTMENT OF HEALTH &HUMAN SERVICES PublicHealthService Food andDrugAdministration 10903NewHampshireAvenue DocumentControlRoom-WO66-G609 SilverSpring,MD20993-0002 APR -7 2011 Synthes % Bonnie J. Smith SeniorRegulatoryAffairsAssociate 1690 Russell Road Paoli, Pennsylvania 19301 Re: Trade/DeviceName:Synthes6.5mmCannulatedScrew Regulation Number: 21 CFR 888.3040 Regulation Name:Smooth or threaded metallicbone fixationfastener Regulatory Class: Class II Product Code:HWC,OUR Dated: June 10,2002 Received: June 12,2002 De...</code> |
* Loss: [<code>MultipleNegativesRankingLoss</code>](https://sbert.net/docs/package_reference/sentence_transformer/losses.html#multiplenegativesrankingloss) with these parameters:
  ```json
  {
      "scale": 20.0,
      "similarity_fct": "cos_sim",
      "gather_across_devices": false,
      "directions": [
          "query_to_doc"
      ],
      "partition_mode": "joint",
      "hardness_mode": null,
      "hardness_strength": 0.0
  }
  ```

### Training Hyperparameters
#### Non-Default Hyperparameters

- `per_device_train_batch_size`: 32
- `num_train_epochs`: 1
- `learning_rate`: 2e-05
- `warmup_steps`: 0.1
- `fp16`: True
- `seed`: 4705
- `batch_sampler`: no_duplicates

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `per_device_train_batch_size`: 32
- `num_train_epochs`: 1
- `max_steps`: -1
- `learning_rate`: 2e-05
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: None
- `warmup_steps`: 0.1
- `optim`: adamw_torch_fused
- `optim_args`: None
- `weight_decay`: 0.0
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `optim_target_modules`: None
- `gradient_accumulation_steps`: 1
- `average_tokens_across_devices`: True
- `max_grad_norm`: 1.0
- `label_smoothing_factor`: 0.0
- `bf16`: False
- `fp16`: True
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `use_liger_kernel`: False
- `liger_kernel_config`: None
- `use_cache`: False
- `neftune_noise_alpha`: None
- `torch_empty_cache_steps`: None
- `auto_find_batch_size`: False
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `include_num_input_tokens_seen`: no
- `log_level`: passive
- `log_level_replica`: warning
- `disable_tqdm`: False
- `project`: huggingface
- `trackio_space_id`: None
- `trackio_bucket_id`: None
- `trackio_static_space_id`: None
- `per_device_eval_batch_size`: 8
- `prediction_loss_only`: True
- `eval_on_start`: False
- `eval_do_concat_batches`: True
- `eval_use_gather_object`: False
- `eval_accumulation_steps`: None
- `include_for_metrics`: []
- `batch_eval_metrics`: False
- `save_only_model`: False
- `save_on_each_node`: False
- `enable_jit_checkpoint`: False
- `push_to_hub`: False
- `hub_private_repo`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_always_push`: False
- `hub_revision`: None
- `load_best_model_at_end`: False
- `ignore_data_skip`: False
- `restore_callback_states_from_checkpoint`: False
- `full_determinism`: False
- `seed`: 4705
- `data_seed`: None
- `use_cpu`: False
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `parallelism_config`: None
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `dataloader_prefetch_factor`: None
- `dataloader_multiprocessing_context`: None
- `dataloader_in_order`: True
- `remove_unused_columns`: True
- `label_names`: None
- `train_sampling_strategy`: random
- `length_column_name`: length
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `ddp_static_graph`: None
- `ddp_backend`: None
- `ddp_timeout`: 1800
- `fsdp`: None
- `fsdp_config`: None
- `deepspeed`: None
- `debug`: []
- `skip_memory_metrics`: True
- `do_predict`: False
- `resume_from_checkpoint`: None
- `local_rank`: -1
- `prompts`: None
- `batch_sampler`: no_duplicates
- `multi_dataset_batch_sampler`: proportional
- `router_mapping`: {}
- `learning_rate_mapping`: {}
- `activation_checkpointing`: False
- `activation_checkpointing_kwargs`: None
- `warmup_ratio`: None

</details>

### Training Logs
| Epoch  | Step | Training Loss |
|:------:|:----:|:-------------:|
| 0.0706 | 50   | 0.3188        |
| 0.1412 | 100  | 0.1363        |
| 0.2119 | 150  | 0.1455        |
| 0.2825 | 200  | 0.1304        |
| 0.3531 | 250  | 0.1256        |
| 0.4237 | 300  | 0.1215        |
| 0.4944 | 350  | 0.1133        |
| 0.5650 | 400  | 0.1117        |
| 0.6356 | 450  | 0.1288        |
| 0.7062 | 500  | 0.1175        |
| 0.7768 | 550  | 0.1004        |
| 0.8475 | 600  | 0.0931        |
| 0.9181 | 650  | 0.1035        |
| 0.9887 | 700  | 0.1257        |


### Training Time
- **Training**: 19.3 minutes

### Framework Versions
- Python: 3.13.16
- Sentence Transformers: 6.3.0
- Transformers: 5.22.1
- PyTorch: 2.14.1+cu130
- Accelerate: 1.15.0
- Datasets: 4.8.5
- Tokenizers: 0.23.3

## Additional Resources

- [Training and Finetuning Embedding Models with Sentence Transformers](https://huggingface.co/blog/train-sentence-transformers): the end-to-end guide for training or finetuning Sentence Transformer models.
- [Introduction to Matryoshka Embedding Models](https://huggingface.co/blog/matryoshka): variable-size embeddings that can be truncated with minimal quality loss.
- [Binary and Scalar Embedding Quantization for Significantly Faster & Cheaper Retrieval](https://huggingface.co/blog/embedding-quantization): post-training compression of embedding vectors.
- [Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/multimodal-sentence-transformers): use text, image, audio, and video models through the same API.
- [Training and Finetuning Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-multimodal-sentence-transformers): train multimodal embedding models, with a Visual Document Retrieval walkthrough.

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

#### MultipleNegativesRankingLoss
```bibtex
@misc{oord2019representationlearningcontrastivepredictive,
      title={Representation Learning with Contrastive Predictive Coding},
      author={Aaron van den Oord and Yazhe Li and Oriol Vinyals},
      year={2019},
      eprint={1807.03748},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/1807.03748},
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->