# SPDX-License-Identifier: Apache-2.0
"""Long-context memory settings survive a settings file of the current version."""

import json

from omlx.model_settings import SETTINGS_VERSION, ModelSettingsManager


def test_long_context_settings_load(tmp_path):
    entry = {"dflash_enabled": True, "dflash_draft_window_size": 1024, "dflash_draft_vocabulary": False,
             "prefill_step_size": 512, "vision_encoder_on_demand": True}
    (tmp_path / "model_settings.json").write_text(json.dumps({"version": SETTINGS_VERSION, "models": {"m": entry}}))
    s = ModelSettingsManager(tmp_path).get_settings("m")
    assert (s.dflash_draft_window_size, s.dflash_draft_vocabulary, s.prefill_step_size, s.vision_encoder_on_demand) == (
        1024, False, 512, True)


def test_a_file_without_a_version_drops_the_retired_ui_values(tmp_path):
    # Files written before settings v4 carry UI-saved DFlash values; they are dropped once.
    (tmp_path / "model_settings.json").write_text(json.dumps({"models": {"m": {"dflash_draft_window_size": 1024}}}))
    assert ModelSettingsManager(tmp_path).get_settings("m").dflash_draft_window_size is None
