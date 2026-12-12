"""Build a tiny randomly initialised sentence-transformers model with bge-m3's structure (XLM-RoBERTa encoder,
CLS pooling, L2 normalisation), fully offline, for CPU end-to-end tests of the runner.

Usage: python tests/make_tiny_model.py V2_DATA_DIR OUT_DIR
"""
import os, sys

import pandas as pd
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel
from sentence_transformers import SentenceTransformer, models as stm


def main(data, out):
    texts = pd.read_parquet(os.path.join(data, "corpus.parquet"), columns=["text"]).text.sample(5000, random_state=0).tolist()
    tok = Tokenizer(models.Unigram())
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    special = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]  # XLM-R ids: <s>=0 <pad>=1 </s>=2 <unk>=3
    tok.train_from_iterator(texts, trainers.UnigramTrainer(vocab_size=3000, special_tokens=special, unk_token="<unk>"))
    tok.post_processor = processors.TemplateProcessing(single="<s> $A </s>", pair="<s> $A </s> </s> $B </s>",
                                                       special_tokens=[("<s>", 0), ("</s>", 2)])
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>",
                                     pad_token="<pad>", mask_token="<mask>", cls_token="<s>", sep_token="</s>",
                                     model_max_length=1024)
    cfg = XLMRobertaConfig(vocab_size=len(hf_tok), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                           intermediate_size=64, max_position_embeddings=1026, pad_token_id=1, bos_token_id=0, eos_token_id=2)
    raw = os.path.join(out, "_hf"); os.makedirs(raw, exist_ok=True)
    XLMRobertaModel(cfg).save_pretrained(raw); hf_tok.save_pretrained(raw)
    tr = stm.Transformer(raw, max_seq_length=512)
    pool = stm.Pooling(tr.get_embedding_dimension(), pooling_mode="cls")
    st = SentenceTransformer(modules=[tr, pool, stm.Normalize()], device="cpu")
    st.save(out)
    v = SentenceTransformer(out, device="cpu").encode(["a test device", "another"], normalize_embeddings=True)
    print("tiny model saved to", out, "dim", v.shape, "vocab", len(hf_tok))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
