"""Tests for the aperture-array baseline checks (modules/utils/helpers/aperture_array.py)."""

import copy
from pathlib import Path

import pytest
import yaml

from modules.utils.helpers.aperture_array import check_baselines

APERTURE_YAML = (
    Path(__file__).resolve().parents[1] / "config/aperture_array_double_bracewell.yaml"
)


@pytest.fixture
def array_def():
    with open(APERTURE_YAML, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def test_config_file_baselines_pass(array_def):
    baselines = check_baselines(array_def, str(APERTURE_YAML))
    assert baselines["nulling_m"] == pytest.approx(9.9)
    assert baselines["imaging_m"] == pytest.approx(6 * 9.9)
    assert baselines["ratio"] == pytest.approx(6.0)


def test_no_baselines_block_is_not_checked(array_def):
    del array_def["baselines"]
    assert not check_baselines(array_def)


def test_moved_aperture_is_caught(array_def):
    moved = copy.deepcopy(array_def)
    moved["apertures"][1]["x_m"] = 6.0  # nulling pair 00-01 no longer 9.9 m apart
    with pytest.raises(ValueError, match="nulling baseline pair"):
        check_baselines(moved)


def test_wrong_ratio_is_caught(array_def):
    array_def["baselines"]["imaging_to_nulling_ratio"] = 5
    with pytest.raises(ValueError, match="imaging_to_nulling_ratio"):
        check_baselines(array_def)


def test_nulling_pair_not_180_deg_apart_in_dark_output_is_caught(array_def):
    # swap the roles: declare the imaging pairs as the nulling ones (lengths swapped
    # too, so only the phase check can catch it)
    nulling = array_def["baselines"]["nulling"]
    imaging = array_def["baselines"]["imaging"]
    nulling["pairs"], imaging["pairs"] = imaging["pairs"], nulling["pairs"]
    nulling["length_m"], imaging["length_m"] = imaging["length_m"], nulling["length_m"]
    array_def["baselines"]["imaging_to_nulling_ratio"] = (
        imaging["length_m"] / nulling["length_m"]
    )
    with pytest.raises(ValueError, match="not 180 deg"):
        check_baselines(array_def)


def test_unknown_aperture_name_is_caught(array_def):
    array_def["baselines"]["imaging"]["pairs"][0] = ["aperture_00", "aperture_99"]
    with pytest.raises(ValueError, match="no aperture named aperture_99"):
        check_baselines(array_def)
