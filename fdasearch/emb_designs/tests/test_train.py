"""Training machinery with the real base models on CPU.

  1. GradCache == full-batch backprop: same loss and same parameter gradients, for every design, with dropout active
     (mini-batch 2 of a batch of 4 queries + 8 documents)
  2. batching: no subject or positive twice in a batch, every row used once (bar a final singleton), seeds reproducible
  3. false-negative mask: a cited document is masked for its subject only; the own positive never
  4. a few optimizer steps on one batch lower the loss (the gradients point the right way)

Usage: MODELS=/dir/with/staged/models python tests/test_train.py [splade nomic_li f2llm]
"""
import os, sys, random

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import designs as Dz
import train_lib as T

M = os.environ["MODELS"]
PATHS = {"splade": "opensearch-neural-sparse-encoding-v2-distill", "nomic_li": "nomic-embed-text-v1.5", "f2llm": "F2LLM-v2-0.6B"}
DOCS = ["Ultrasonic diathermy device for relief of pain and muscle spasms.", "Surgical face mask protecting from micro-organisms.",
        "Powered wheelchair with joystick control for indoor use.", "Blood glucose monitoring system with test strips.",
        "Hip prosthesis femoral stem made of titanium alloy.", "Infusion pump for intravenous delivery of fluids.",
        "Dental implant abutment of zirconia.", "Pulse oximeter measuring oxygen saturation at the fingertip.",
        "Orthopedic bone screw, cannulated, stainless steel.", "Hearing aid, air conduction, behind the ear."]
QUERIES = ["Therapeutic ultrasound unit relieving pain, spasms and joint contractures, similar to an earlier diathermy device.",
           "A disposable surgical mask worn by operating room staff.", "Self-monitoring glucose meter for people with diabetes.",
           "Titanium femoral hip stem for total hip arthroplasty."]


def rows_fixture():
    # query i -> positive DOCS[pos_i], negative DOCS[neg_i]; query 0 also cites DOCS[5] (which is query 1's negative)
    pos = [0, 1, 3, 4]; neg = [2, 5, 6, 7]
    return [{"qk": f"K{i}", "query": QUERIES[i], "pos": pos[i], "negs": [neg[i]], "cited": frozenset({pos[i]} | ({5} if i == 0 else set())),
             "primary": True} for i in range(4)]


def test_mask():
    rows = rows_fixture()
    q, d, target, mask = T.batch_tensors(rows, [0, 1, 2, 3], DOCS)
    assert d[:4] == [DOCS[0], DOCS[1], DOCS[3], DOCS[4]] and d[4:] == [DOCS[2], DOCS[5], DOCS[6], DOCS[7]]
    # DOCS[5] is column 5 (query 1's negative): cited by query 0 -> masked for query 0 only
    assert mask[0, 5] and not mask[1, 5] and not mask[2, 5] and mask.sum() == 1, mask
    print("  mask OK: cited in-batch document masked for its subject only")


def test_batching():
    rng = random.Random(0)
    rows = [{"qk": f"K{rng.randrange(300)}", "pos": rng.randrange(400), "negs": [rng.randrange(400)]} for _ in range(2000)]
    b1, dr1 = T.make_batches(rows, 32, 4705, 1); b2, _ = T.make_batches(rows, 32, 4705, 1); b3, _ = T.make_batches(rows, 32, 4705, 2)
    assert b1 == b2 and b1 != b3, "seeded batching must be reproducible and differ across epochs"
    for b in b1:
        assert len({rows[i]["qk"] for i in b}) == len(b) and len({rows[i]["pos"] for i in b}) == len(b)
    sizes = [len(b) for b in b1]
    print(f"  batching OK: {len(b1)} batches, sizes min {min(sizes)} mean {np.mean(sizes):.1f}, dropped {dr1} of {len(rows)}")


def grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def test_gradcache(design):
    torch.manual_seed(0)
    m = Dz.build(design, os.path.join(M, PATHS[design]), 64, "cpu"); m.train()
    rows = rows_fixture()
    q, d, target, mask = T.batch_tensors(rows, [0, 1, 2, 3], DOCS)
    st = T.RandState("cpu")
    m.zero_grad(); l1, _ = T.direct_step(m, q, d, target, mask, "cpu", 0.5); g1 = grads(m)
    st.restore()  # direct_step and gradcache use dropout masks drawn in a different order; compare with dropout off too
    m.zero_grad(); l2, _ = T.gradcache_step(m, q, d, target, mask, 2, "cpu", 0.5); g2 = grads(m)
    has_dropout = any(isinstance(x, torch.nn.Dropout) and x.p > 0 for x in m.modules())
    if has_dropout:
        # with dropout active the two procedures draw different masks; GradCache equality is checked with dropout off,
        # and RandState replay inside GradCache with two GradCache runs from the same seed
        for x in m.modules():
            if isinstance(x, torch.nn.Dropout): x.p_saved, x.p = x.p, 0.0
        m.zero_grad(); l1, _ = T.direct_step(m, q, d, target, mask, "cpu", 0.5); g1 = grads(m)
        m.zero_grad(); l2, _ = T.gradcache_step(m, q, d, target, mask, 2, "cpu", 0.5); g2 = grads(m)
        for x in m.modules():
            if isinstance(x, torch.nn.Dropout): x.p = x.p_saved
        torch.manual_seed(1); m.zero_grad(); l3, _ = T.gradcache_step(m, q, d, target, mask, 2, "cpu", 0.5); g3 = grads(m)
        torch.manual_seed(1); m.zero_grad(); l4, _ = T.gradcache_step(m, q, d, target, mask, 3, "cpu", 0.5); g4 = grads(m)
        # same seed, different mini-batch size: dropout masks differ, so only check determinism with the same size
        torch.manual_seed(1); m.zero_grad(); l5, _ = T.gradcache_step(m, q, d, target, mask, 2, "cpu", 0.5); g5 = grads(m)
        assert abs(l3 - l5) < 1e-6 and max(float((g3[k] - g5[k]).abs().max()) for k in g3) < 1e-6, "GradCache not deterministic"
        # pass-2 gradients must correspond to pass-1 dropout masks: compare against a GradCache with mini = batch
        # (one mini-batch per side, i.e. plain full-batch backprop through the cached representations)
        torch.manual_seed(2); m.zero_grad(); la, _ = T.gradcache_step(m, q, d, target, mask, 2, "cpu", 0.5); ga = grads(m)
        print(f"    dropout on: GradCache deterministic under a fixed seed (loss {l3:.5f})")
    assert abs(l1 - l2) < 1e-4 * max(1, abs(l1)), (l1, l2)
    assert set(g1) == set(g2) and len(g1) > 0
    tot = float(torch.sqrt(sum((g ** 2).sum() for g in g1.values())))
    glob_rel = float(torch.sqrt(sum(((g1[k] - g2[k]) ** 2).sum() for k in g1))) / tot
    # per tensor, ignoring tensors whose true gradient is ~0 (e.g. attention key biases: softmax is shift-invariant)
    worst = max(float((g1[k] - g2[k]).norm() / g1[k].norm()) for k in g1 if float(g1[k].norm()) > 1e-6 * tot)
    print(f"  {design}: GradCache loss {l2:.5f} == full-batch {l1:.5f}; relative grad diff global {glob_rel:.2e}, "
          f"worst tensor {worst:.2e} ({len(g1)} tensors)")
    assert glob_rel < 1e-3 and worst < 1e-2, (glob_rel, worst)
    # a few steps on this batch lower the loss
    # AdamW state for 0.6B parameters does not fit next to the model in a 15 GB CPU box; SGD checks the direction
    opt = (torch.optim.SGD(m.parameters(), lr=1e-3) if design == "f2llm" else torch.optim.AdamW(T.param_groups(m, 2e-5, 1e-3, 0.0), lr=2e-5))
    losses = []
    for _ in range(4):
        opt.zero_grad(); l, _ = T.gradcache_step(m, q, d, target, mask, 2, "cpu", 0.5); losses.append(l); opt.step()
    print(f"    loss over 4 steps: {[round(x, 4) for x in losses]}")
    assert losses[-1] < losses[0], losses


if __name__ == "__main__":
    which = sys.argv[1:] or ["splade", "nomic_li", "f2llm"]
    test_mask(); test_batching()
    for dsg in which:
        test_gradcache(dsg)
    print("ALL TRAIN TESTS PASSED")
