"""Reference outputs of a random Myron Glimmer Tether (torch, CPU, fp32) for the MLX parity test.

Run with Myron's Python: python glimmer_tether_reference.py OUT_DIR CASE
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from myron.tether.model import Qwen4TetherConfig, Qwen4TetherModel

VOCAB = 4096


def main(out: Path, case: str) -> None:
    torch.manual_seed({"nope": 1234, "mixed": 99, "all13": 7, "reader": 11, "reader_abl": 12}[case])
    # all13: every full-attention layer (3, 7, ..., 51), the shipped Glimmer Tether layout.
    cfg = Qwen4TetherConfig.glimmer_defaults(num_draft_layers=13 if case == "all13" else (4 if case.startswith("reader") else 5))
    cfg.vocab_size = VOCAB
    if case == "mixed":
        cfg.target_kv_nope = tuple(i % 2 == 0 for i in range(cfg.num_draft_layers))
    reader = case.startswith("reader")
    if reader:
        # The Glimmer reader over target layers 48-51 (local 48-50, global 51), Myron 2c474f0.
        cfg.cross_reader = "glimmer"
        cfg.target_kv_layer_ids = (48, 49, 50, 51)
        cfg.target_kv_nope = (False, False, False, True)
        cfg.target_kv_windows = (2048, 2048, 2048, 0) if case == "reader" else (512, 512, 512, -1024)
        cfg.cross_num_q_heads = 32
        cfg.qk_scale_factor = 3.87
        cfg.query_pos_offset = 1
    model = Qwen4TetherModel(cfg).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            # Trained-looking values: weights keep their init scale; norms, gates and conv kernels move off it.
            p.add_(torch.randn_like(p) * (0.01 if p.ndim == 2 and "slot" not in name else 0.1))
    ckpt = out / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(ckpt)
    save_file(model.export_inference_state_dict(torch.float32), str(ckpt / "model.safetensors"))

    hidden = cfg.hidden_size
    embed = torch.randn(VOCAB, hidden)
    head = torch.randn(VOCAB, hidden) * 0.03
    k_blk = cfg.default_block_size
    data = {"embed": embed, "head": head}
    # Contexts past kv_window_size, so the sinks and the local window both bind, and inside it.
    for name, ctx in (("long", 2500 if reader else 2000), ("short", 300)):
        kv = [(torch.randn(1, 2, ctx, 128), torch.randn(1, 2, ctx, 128)) for _ in cfg.target_kv_layer_ids]
        anchor_hidden = torch.randn(1, hidden) * 3
        bonus = torch.tensor([int(torch.randint(0, VOCAB, (1,)))])
        anchor = torch.tensor([ctx - 1])
        if reader:
            mask = model.build_layer_masks(anchor.view(1, 1), ctx, k_blk)
        else:
            mask = model.build_window_bool_mask(anchor.view(1, 1), ctx, k_blk)
        with torch.no_grad():
            tokens, _ = model.draft_greedy(
                bonus, anchor_hidden, kv, anchor,
                embed_fn=lambda ids: F.embedding(ids, embed),
                lm_head_fn=lambda h: F.linear(h, head),
                gather_lm_rows_fn=lambda ids: head[ids],
                block_size=k_blk, bool_attn_mask=mask,
            )
            bonus_emb = F.embedding(bonus, embed)
            u, base = model.forward_features(
                bonus_emb.unsqueeze(1), anchor_hidden.unsqueeze(1), kv, anchor.view(1, 1),
                block_size=k_blk, bool_attn_mask=mask,
            )
            u, base = u.squeeze(1), base.squeeze(1)
            logits = F.linear(base, head)
            fb = model.token_feedback
            top_vals, top_ids = torch.topk(logits, k=cfg.shortlist_k, dim=-1)
            u_feat = fb.project_u(u)
            state = fb.zero_state((1,), u.device, u.dtype)
            prev, scores, chosen = bonus_emb, [], []
            for s in range(k_blk):
                delta, state = fb.step(u_feat[:, s], model.enorm(prev), state)
                sc = top_vals[:, s] + torch.bmm(head[top_ids[:, s]], delta.unsqueeze(-1)).squeeze(-1)
                nxt = top_ids[:, s].gather(1, sc.argmax(-1, keepdim=True)).squeeze(1)
                scores.append(sc)
                chosen.append(nxt)
                prev = F.embedding(nxt, embed)
            assert torch.equal(torch.stack(chosen, 1), tokens), "manual feedback loop differs from draft_greedy"
        data.update({
            f"{name}.k": torch.stack([k for k, _ in kv]), f"{name}.v": torch.stack([v for _, v in kv]),
            f"{name}.anchor_hidden": anchor_hidden, f"{name}.bonus": bonus,
            f"{name}.tokens": tokens, f"{name}.u": u, f"{name}.base": base, f"{name}.logits": logits,
            f"{name}.scores": torch.stack(scores, 1), f"{name}.cand_ids": top_ids,
        })
    np.savez(out / "ref.npz", **{k: v.numpy() for k, v in data.items()})
    (out / "meta.json").write_text(json.dumps({"case": case, "k_blk": k_blk}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
