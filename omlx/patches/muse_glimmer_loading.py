# SPDX-License-Identifier: Apache-2.0
"""Load Muse Glimmer's text path without constructing its vision modules."""

from pathlib import Path

import logging

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm import utils
from mlx_vlm.models import muse_glimmer

from ..model_discovery import GLIMMER_VISION_PREFIXES


class TextOnlyGlimmer(muse_glimmer.Model):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.model_type = config.model_type
        self.language_model = muse_glimmer.LanguageModel(config.text_config)


def load_text_only(path: str, *, trust_remote_code: bool = False, lazy: bool = False):
    model_path = Path(path)
    config = utils.load_config(model_path)
    args = muse_glimmer.ModelConfig.from_dict(config)
    args = utils.apply_generation_config_defaults(args, config)
    model = TextOnlyGlimmer(args)
    weights = {}
    for shard in sorted(model_path.glob("*.safetensors")):
        weights.update(
            (key, value)
            for key, value in mx.load(str(shard)).items()
            if not key.startswith(GLIMMER_VISION_PREFIXES)
        )
    utils.load_model_weights(
        model, config, model.sanitize(weights), model_path, lazy=lazy
    )
    processor = utils.load_processor(
        model_path,
        True,
        eos_token_ids=args.eos_token_id,
        trust_remote_code=trust_remote_code,
    )
    return model, processor


logger = logging.getLogger(__name__)


def defer_vision(model: nn.Module, path: str) -> int:
    """Drop the vision encoder's weights; the first image request reads them back.

    The modules keep their (quantized) structure, so the checkpoint's vision
    tensors load into them as they are. Returns the bytes released.
    """
    vision = {
        name: arr
        for name, arr in tree_flatten(model.parameters())
        if name.startswith(GLIMMER_VISION_PREFIXES)
    }
    if not vision:
        return 0
    released = sum(int(arr.nbytes) for arr in vision.values())
    model.update(
        tree_unflatten([(name, mx.zeros((0,), dtype=arr.dtype)) for name, arr in vision.items()])
    )
    names = set(vision)
    del vision
    mx.clear_cache()

    def load_vision() -> None:
        weights = {}
        for shard in sorted(Path(path).glob("*.safetensors")):
            weights.update(
                (key, value)
                for key, value in mx.load(str(shard)).items()
                if key.startswith(GLIMMER_VISION_PREFIXES)
            )
        weights = {k: v for k, v in model.sanitize(weights).items() if k in names}
        missing = names - set(weights)
        if missing:
            raise RuntimeError(f"vision weights missing from {path}: {sorted(missing)[:4]}")
        model.update(tree_unflatten(list(weights.items())))
        mx.eval(list(weights.values()))
        model._vision_loader = None
        logger.info("Muse Glimmer vision encoder loaded on demand (%.2f GB)", released / 1e9)

    model._vision_loader = load_vision
    logger.info("Muse Glimmer vision encoder deferred until an image request (%.2f GB released)",
                released / 1e9)
    return released
