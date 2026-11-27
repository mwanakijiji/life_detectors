"""Checks on the aperture-array YAML (which aperture pairs form which baseline)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import logging

import numpy as np

logger = logging.getLogger(__name__)

# relative tolerance on the declared baseline lengths and their ratio
BASELINE_RTOL = 1e-6


def check_baselines(aperture_array_definition: dict, file_name: str = "") -> dict:
    """
    Check the YAML's ``baselines`` block against the aperture positions and the dark
    outputs' phases, and return the baselines.

    The block names which aperture pairs form the nulling and the imaging baselines:

        baselines:
          nulling:
            length_m: 9.9
            pairs: [[aperture_00, aperture_01], [aperture_02, aperture_03]]
          imaging:
            length_m: 59.4
            pairs: [[aperture_00, aperture_02], [aperture_01, aperture_03]]
          imaging_to_nulling_ratio: 6

    Checks (ValueError on any mismatch):
      - every listed pair is separated by its baseline's length_m
      - imaging length_m / nulling length_m = imaging_to_nulling_ratio
      - the two apertures of each nulling pair are 180 deg apart in every output whose
        name contains "dark"

    Returns {"nulling_m": b_n, "imaging_m": b_i, "ratio": b_i / b_n}, or {} if the
    file has no ``baselines`` block (nothing to check).
    """
    baselines = aperture_array_definition.get("baselines")
    if not baselines:
        return {}
    where = f" in {file_name}" if file_name else ""

    # aperture name -> (x, y) position in m
    positions = {
        aperture["name"]: np.array([float(aperture["x_m"]), float(aperture["y_m"])])
        for aperture in aperture_array_definition["apertures"]
    }
    # aperture name -> index into each output's phase_vector_deg
    index = {
        aperture["name"]: i
        for i, aperture in enumerate(aperture_array_definition["apertures"])
    }

    # each listed pair is separated by its baseline's length
    for kind in ("nulling", "imaging"):
        length_m = float(baselines[kind]["length_m"])
        for name_a, name_b in baselines[kind]["pairs"]:
            for name in (name_a, name_b):
                if name not in positions:
                    raise ValueError(
                        f"{kind} baseline pair ({name_a}, {name_b}){where}: no aperture "
                        f"named {name}"
                    )
            separation_m = float(np.linalg.norm(positions[name_b] - positions[name_a]))
            if not np.isclose(separation_m, length_m, rtol=BASELINE_RTOL, atol=0.0):
                raise ValueError(
                    f"{kind} baseline pair ({name_a}, {name_b}){where} is "
                    f"{separation_m:.6g} m apart, but {kind} length_m = {length_m:.6g} m"
                )

    # the stated ratio matches the lengths
    nulling_m = float(baselines["nulling"]["length_m"])
    imaging_m = float(baselines["imaging"]["length_m"])
    ratio = float(baselines["imaging_to_nulling_ratio"])
    if not np.isclose(imaging_m / nulling_m, ratio, rtol=BASELINE_RTOL, atol=0.0):
        raise ValueError(
            f"imaging / nulling baseline{where} = {imaging_m:.6g} / {nulling_m:.6g} m = "
            f"{imaging_m / nulling_m:.6g}, but imaging_to_nulling_ratio = {ratio:.6g}"
        )

    # nulling pairs are 180 deg apart in the dark outputs
    for output in aperture_array_definition.get("outputs", []):
        if "dark" not in output["name"]:
            continue
        phases_deg = output["phase_vector_deg"]
        for name_a, name_b in baselines["nulling"]["pairs"]:
            diff_deg = (phases_deg[index[name_b]] - phases_deg[index[name_a]]) % 360.0
            if not np.isclose(diff_deg, 180.0):
                raise ValueError(
                    f"nulling pair ({name_a}, {name_b}){where}: phase difference in "
                    f"{output['name']} is {diff_deg:g} deg, not 180 deg"
                )

    return {"nulling_m": nulling_m, "imaging_m": imaging_m, "ratio": ratio}
