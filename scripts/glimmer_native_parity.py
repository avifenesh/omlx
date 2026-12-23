"""MLX Glimmer-native drafter vs the Myron reference (same target quant bytes, same checkpoint)."""
import sys, json
import numpy as np
sys.path.insert(0, sys.argv[1])
QUANT, CK, REF = sys.argv[2], sys.argv[3], sys.argv[4]
import mlx.core as mx
from omlx.patches.mlx_vlm_muse_glimmer_compat import apply_mlx_vlm_muse_glimmer_compat_patch
apply_mlx_vlm_muse_glimmer_compat_patch()
from mlx_vlm import load
from omlx.speculative.dflash.glimmer_native import load_glimmer_native_model, native_draft
model, _ = load(QUANT)
lm = model.language_model
nat = load_glimmer_native_model(CK, dtype=mx.float32)
ref = np.load(REF)
cases = sorted({k.split('_')[0] for k in ref.files})
out = []
for c in cases:
    g = lambda n: ref[f"{c}_{n}"]
    ctx = [(mx.array(g(f"k{i}")).astype(mx.bfloat16).transpose(1, 0, 2)[None], mx.array(g(f"v{i}")).astype(mx.bfloat16).transpose(1, 0, 2)[None]) for i in range(4)]
    toks = [int(x) for x in g("tokens")]
    t, finals = native_draft(nat, lm.model, lm.lm_head, mx.array(g("state")).astype(mx.bfloat16), toks[0], int(g("anchor")[0]),
                             ctx, 8, return_hidden=True, forced=toks[1:])
    mine = np.array(mx.concatenate([f.reshape(1, -1) for f in finals]).astype(mx.float32))
    theirs = g("final")
    cos = (mine * theirs).sum(-1) / (np.linalg.norm(mine, axis=-1) * np.linalg.norm(theirs, axis=-1))
    agree = (np.array(t) == g("greedy")).astype(float)
    out.append({"case": c, "ctx": int(g("k3").shape[0]), "cos": [round(float(x), 5) for x in cos], "greedy_agree": float(agree.mean())})
    print(out[-1], flush=True)
print(json.dumps({"mean_cos": float(np.mean([np.mean(o["cos"]) for o in out])), "mean_agree": float(np.mean([o["greedy_agree"] for o in out]))}))
