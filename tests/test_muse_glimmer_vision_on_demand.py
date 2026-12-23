# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer's vision encoder deferred at load: weights released, read back on the first image."""

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten, tree_map


@pytest.fixture(autouse=True)
def _cpu():
    with mx.stream(mx.cpu):
        yield


def _tiny_model():
    from omlx.patches.mlx_vlm_muse_glimmer_compat import apply_mlx_vlm_muse_glimmer_compat_patch

    apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.models import muse_glimmer

    cfg = muse_glimmer.ModelConfig.from_dict({
        "model_type": "muse_glimmer", "out_hidden_size": 128, "projector_hidden_size": 64,
        "text_config": {"vocab_size": 300, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 4,
                        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32},
        "vision_config": {"hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 2,
                          "num_hidden_layers": 2, "patch_size": 14, "merge_size": 2},
    })
    mx.random.seed(0)
    model = muse_glimmer.Model(cfg)
    model.update(tree_map(lambda p: mx.random.normal(p.shape) * 0.05, model.parameters()))
    mx.eval(model.parameters())
    return model


def test_deferred_vision_reloads_the_same_weights(tmp_path):
    from omlx.patches.muse_glimmer_loading import defer_vision

    model = _tiny_model()
    flat = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {"model." + k: v for k, v in flat.items()})
    vision = {k: v for k, v in flat.items() if k.startswith(("vision_tower.", "vision_adapter.", "vision_projection."))}
    assert vision

    released = defer_vision(model, str(tmp_path))
    assert released == sum(v.nbytes for v in vision.values())
    now = dict(tree_flatten(model.parameters()))
    assert all(now[k].size == 0 for k in vision)
    assert all(now[k].size > 0 for k in flat if k not in vision)

    model._vision_loader()  # what the first image request runs
    back = dict(tree_flatten(model.parameters()))
    for k, v in vision.items():
        assert mx.array_equal(back[k], v), k
    assert getattr(model, "_vision_loader", None) is None
