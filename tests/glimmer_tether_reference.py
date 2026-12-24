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


def _v1_config(case: str) -> Qwen4TetherConfig:
    """The dual-state (tether_version 1) layouts of the reference run: stage B reads six global layers
    with an auxiliary local reader each; stages C/D read four global layers with token feedback, whose
    cell reads its raw state (C/D) or its normed state (later runs)."""
    common = dict(
        tether_version=1, target_model_type="muse_glimmer_text", target_family="glimmer", hidden_size=6656,
        hc_count=1, use_anchor_residual=True, residual_output_norm=True, clamp_feedback_gate=True,
        d_draft=1024, intermediate_size=2816, self_num_heads=16, self_head_dim=64, target_num_kv_heads=2,
        target_head_dim=128, cross_num_q_heads=32, rotary_dim=128, rope_theta=500000.0, rms_norm_eps=1e-5,
        shortlist_k=64, feedback_from_slot0=False, use_dynamic_conv=False, split_swiglu_proj=False,
        feedback_dim=0, cross_reader="glimmer", qk_scale_factor=3.87, query_pos_offset=1, use_ple_ngram=False,
        eos_token_id=200001,
    )
    if case == "v1_aux":
        layers = (31, 35, 39, 43, 47, 51)
        return Qwen4TetherConfig(
            **common, num_draft_layers=6, max_block_size=8, default_block_size=8, target_kv_layer_ids=layers,
            target_kv_nope=(True,) * 6, target_kv_windows=(0,) * 6, reader_post_norm_eps=1e-8,
            use_token_feedback=False, aux_kv_layer_ids=(30, 34, 38, 42, 46, 50), aux_kv_windows=(2048,) * 6,
        )
    layers = (39, 43, 47, 51)
    return Qwen4TetherConfig(
        **common, num_draft_layers=4, max_block_size=6, default_block_size=6, target_kv_layer_ids=layers,
        target_kv_nope=(True,) * 4, target_kv_windows=(0,) * 4,
        reader_post_norm_eps=1e-8 if case == "v1_raw" else 1e-5, use_token_feedback=True,
        feedback_norm_state_input=case == "v1_norm",
    )


def _trained(out: Path, src: Path):
    """A trained checkpoint as Myron loads it; the MLX side reads the same directory."""
    from safetensors.torch import load_file

    cfg = Qwen4TetherConfig.from_pretrained(src)
    if "feedback_norm_state_input" not in json.loads((src / "config.json").read_text()):
        # Written before the flag: the reference C/D runs trained the cell on its raw state (clamped gate).
        cfg.feedback_norm_state_input = not cfg.clamp_feedback_gate
    model = Qwen4TetherModel(cfg).float().eval()
    state = {k: v.float() for k, v in load_file(str(src / "model.safetensors")).items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("rotary_emb.")]
    assert not missing and not unexpected, (missing, unexpected)
    ckpt = out / "ckpt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    if not ckpt.exists():
        ckpt.symlink_to(src.resolve())
    return cfg, model


def main(out: Path, case: str) -> None:
    if case.startswith("ckpt="):
        torch.manual_seed(31)
        cfg, model = _trained(out, Path(case[5:]))
        return _outputs(out, case, cfg, model, reader=True)
    torch.manual_seed({"nope": 1234, "mixed": 99, "all13": 7, "reader": 11, "reader_abl": 12,
                       "v1_aux": 21, "v1_raw": 22, "v1_norm": 23}[case])
    if case.startswith("v1_"):
        cfg = _v1_config(case)
    else:
        # all13: every full-attention layer (3, 7, ..., 51), the shipped Glimmer Tether layout.
        cfg = Qwen4TetherConfig.glimmer_defaults(num_draft_layers=13 if case == "all13" else (4 if case.startswith("reader") else 5))
    cfg.vocab_size = VOCAB
    if case == "mixed":
        cfg.target_kv_nope = tuple(i % 2 == 0 for i in range(cfg.num_draft_layers))
    reader = case.startswith("reader") or case.startswith("v1_")
    if case.startswith("reader"):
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

    _outputs(out, case, cfg, model, reader)


def _outputs(out: Path, case: str, cfg, model, reader: bool) -> None:
    hidden = cfg.hidden_size
    embed = torch.randn(VOCAB, hidden)
    head = torch.randn(VOCAB, hidden) * 0.03
    k_blk = cfg.default_block_size
    data = {"embed": embed, "head": head}
    # Contexts past kv_window_size, so the sinks and the local window both bind, and inside it.
    for name, ctx in (("long", 2500 if reader else 2000), ("short", 300)):
        kv = [(torch.randn(1, 2, ctx, 128), torch.randn(1, 2, ctx, 128))
              for _ in (*cfg.target_kv_layer_ids, *cfg.aux_kv_layer_ids)]
        anchor_hidden = torch.randn(1, hidden) * 3
        bonus = torch.tensor([int(torch.randint(0, VOCAB, (1,)))])
        anchor = torch.tensor([ctx - 1])
        if reader:
            mask = model.build_layer_masks(anchor.view(1, 1), ctx, k_blk)
        else:
            mask = model.build_window_bool_mask(anchor.view(1, 1), ctx, k_blk)
        with torch.no_grad():
            draft = model.draft_greedy if model.token_feedback is not None else None
            tokens = None if draft is None else draft(
                bonus, anchor_hidden, kv, anchor,
                embed_fn=lambda ids: F.embedding(ids, embed),
                lm_head_fn=lambda h: F.linear(h, head),
                gather_lm_rows_fn=lambda ids: head[ids],
                block_size=k_blk, bool_attn_mask=mask,
            )
            tokens = None if tokens is None else tokens[0]
            bonus_emb = F.embedding(bonus, embed)
            u, base = model.forward_features(
                bonus_emb.unsqueeze(1), anchor_hidden.unsqueeze(1), kv, anchor.view(1, 1),
                block_size=k_blk, bool_attn_mask=mask,
            )
            u, base = u.squeeze(1), base.squeeze(1)
            logits = F.linear(base, head)
            fb = model.token_feedback
            scores, cand, chosen = [], [], []
            if fb is None:
                chosen = list(logits.argmax(-1).unbind(1))
            elif cfg.feedback_from_slot0:
                top_vals, top_ids = torch.topk(logits, k=cfg.shortlist_k, dim=-1)
                u_feat = fb.project_u(u)
                state = fb.zero_state((1,), u.device, u.dtype)
                prev = bonus_emb
                for s in range(k_blk):
                    delta, state = fb.step(u_feat[:, s], model.enorm(prev), state)
                    sc = top_vals[:, s] + torch.bmm(head[top_ids[:, s]], delta.unsqueeze(-1)).squeeze(-1)
                    nxt = top_ids[:, s].gather(1, sc.argmax(-1, keepdim=True)).squeeze(1)
                    scores.append(sc)
                    cand.append(top_ids[:, s])
                    chosen.append(nxt)
                    prev = F.embedding(nxt, embed)
            else:
                chosen = [logits[:, 0].argmax(-1)]
                top_vals, top_ids = torch.topk(logits[:, 1:], k=cfg.shortlist_k, dim=-1)
                u_feat = fb.project_u(u[:, 1:])
                state = fb.zero_state((1,), u.device, u.dtype)
                for s in range(k_blk - 1):
                    delta, state = fb.step(u_feat[:, s], model.enorm(F.embedding(chosen[-1], embed)), state)
                    sc = top_vals[:, s] + torch.bmm(head[top_ids[:, s]], delta.unsqueeze(-1)).squeeze(-1)
                    nxt = top_ids[:, s].gather(1, sc.argmax(-1, keepdim=True)).squeeze(1)
                    scores.append(sc)
                    cand.append(top_ids[:, s])
                    chosen.append(nxt)
            if tokens is None:
                tokens = torch.stack(chosen, 1)
            assert torch.equal(torch.stack(chosen, 1), tokens), "manual feedback loop differs from draft_greedy"
        data.update({
            f"{name}.k": torch.stack([k for k, _ in kv]), f"{name}.v": torch.stack([v for _, v in kv]),
            f"{name}.anchor_hidden": anchor_hidden, f"{name}.bonus": bonus,
            f"{name}.tokens": tokens, f"{name}.u": u, f"{name}.base": base, f"{name}.logits": logits,
            f"{name}.scores": torch.stack(scores, 1) if scores else torch.zeros(1, 0, 1),
            f"{name}.cand_ids": torch.stack(cand, 1) if cand else torch.zeros(1, 0, 1, dtype=torch.long),
        })
    np.savez(out / "ref.npz", **{k: v.numpy() for k, v in data.items()})
    (out / "meta.json").write_text(json.dumps({"case": case, "k_blk": k_blk}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
