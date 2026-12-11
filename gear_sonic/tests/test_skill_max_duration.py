"""VoLo's runner pauses a skill at max_duration_s; the shared profile must load here too."""

from pathlib import Path

import pytest
import yaml

from gear_sonic.utils.inference.harness_profile import load_profile

FIXTURE = Path(__file__).parent / "fixtures/g1_profile.yaml"


def write(tmp_path, value):
    data = yaml.safe_load(FIXTURE.read_text())
    data["skills"][next(iter(data["skills"]))]["max_duration_s"] = value
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_max_duration_is_optional_and_loaded():
    assert all(s.max_duration_s is None for s in load_profile(FIXTURE).skills.values())


@pytest.mark.parametrize("value", [15, 15.0, 0.5])
def test_max_duration_loads(tmp_path, value):
    skills = load_profile(write(tmp_path, value)).skills
    assert next(iter(skills.values())).max_duration_s == value


@pytest.mark.parametrize("value", [0, -1.0, float("nan"), float("inf"), True, "15", None])
def test_bad_max_duration_is_refused(tmp_path, value):
    with pytest.raises(ValueError):
        load_profile(write(tmp_path, value))
