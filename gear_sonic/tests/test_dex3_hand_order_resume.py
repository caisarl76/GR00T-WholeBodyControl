"""Resuming a Dex3 dataset must not mix API-order and model-order finger vectors."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from gear_sonic.data.exporter import Gr00tDataExporter
from gear_sonic.data.pico_hand_features import DEX3_HAND_ORDER
from gear_sonic.scripts.run_data_exporter import dataset_script_config

MODALITY = {"state": {}, "action": {}, "video": {}, "annotation": {}}
LEGACY_FEATURES = {
    "observation.state": {"dtype": "float64", "shape": (43,), "names": [str(i) for i in range(43)]}
}
MANAGED_FEATURES = {
    **LEGACY_FEATURES,
    "teleop.hand_sample_generation": {"dtype": "int64", "shape": (1,), "names": ["generation"]},
}


def _config(**changes):
    values = {
        "hand_profile": "dex3",
        "legacy_recording_controls": True,
        "record_wrist_cameras": False,
        "use_dummy_camera": True,
    }
    return SimpleNamespace(**{**values, **changes})


def _create(root, features, script_config):
    return Gr00tDataExporter.create(
        save_root=root, fps=50, features=features, modality_config=MODALITY, task="t",
        script_config=script_config,
    )


def _seed(root, features, script_config):
    """Create a dataset and save one episode, so it can be resumed."""
    exporter = _create(root, features, script_config)
    frame = {"observation.state": np.zeros(43, np.float64)}
    if "teleop.hand_sample_generation" in features:
        frame["teleop.hand_sample_generation"] = np.zeros(1, np.int64)
    exporter.add_frame(frame)
    exporter.save_episode()


def _info(root):
    return json.loads((root / "meta" / "info.json").read_text())


def test_new_dex3_dataset_records_its_finger_order_and_resumes(tmp_path):
    script_config = dataset_script_config(_config(), {"robot": "g1"})
    assert script_config["dex3_hand_order"] == DEX3_HAND_ORDER == "model"
    _seed(tmp_path / "new", LEGACY_FEATURES, script_config)
    assert _info(tmp_path / "new")["script_config"]["dex3_hand_order"] == "model"
    _create(tmp_path / "new", LEGACY_FEATURES, script_config)


def test_legacy_resume_of_a_dataset_without_order_marker_is_rejected(tmp_path):
    # A dataset written before the order change: same feature names and shapes, no marker.
    _seed(tmp_path / "old", LEGACY_FEATURES, {"hand_profile": "dex3"})
    with pytest.raises(ValueError, match="finger order"):
        _create(tmp_path / "old", LEGACY_FEATURES, dataset_script_config(_config(), {}))


def test_dataset_with_a_different_order_marker_is_rejected(tmp_path):
    _seed(tmp_path / "api", LEGACY_FEATURES, {"hand_profile": "dex3", "dex3_hand_order": "api"})
    with pytest.raises(ValueError, match="finger order"):
        _create(tmp_path / "api", LEGACY_FEATURES, dataset_script_config(_config(), {}))


def test_managed_dataset_without_marker_is_known_to_be_model_order(tmp_path):
    # Only the exporter that writes model order ever wrote the managed hand fields.
    _seed(tmp_path / "managed", MANAGED_FEATURES, {"hand_profile": "dex3"})
    script_config = dataset_script_config(_config(legacy_recording_controls=False), {})
    _create(tmp_path / "managed", MANAGED_FEATURES, script_config)


def test_operator_can_declare_the_order_of_an_old_dataset(tmp_path):
    root = tmp_path / "declared"
    _seed(root, LEGACY_FEATURES, {"hand_profile": "dex3"})
    info = _info(root)
    info["script_config"]["dex3_hand_order"] = "model"
    (root / "meta" / "info.json").write_text(json.dumps(info))
    _create(root, LEGACY_FEATURES, dataset_script_config(_config(), {}))


def test_inspire_profile_has_no_dex3_order_marker():
    assert "dex3_hand_order" not in dataset_script_config(_config(hand_profile="inspire_ftp"), {})
