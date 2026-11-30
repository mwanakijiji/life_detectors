"""S/N of the chopped dark outputs (output_3_dark - output_4_dark) from the angle HDF5
files, on a (wavelength, DC, QE) cube.

Two S/N estimates are made side by side, per wavelength bin and dark-current value:

    empirical (the final data product, cube.snr): measured from the noisy chopped
        time series itself (the realization of every noise source drawn on the
        detector frames). STUB: empirical_snr_per_bin returns NaN for now.
    analytic (a check, cube.snr_analytic): the matched-filter S/N of the known
        planet signal against the analytic noise of the same readouts,

            S/N_b = sqrt( sum_t P_b(t)^2 / sigma_b(t)^2 ),

        with P(t) = planet_3(t) - planet_4(t), the chopped planet signal (the planet
        components extracted from their noiseless frames), and sigma^2 = sigma_3^2 +
        sigma_4^2 the analytic variance of the chopped measurement (the noise drawn
        on the frames, propagated through the extraction: __error_analytic). The
        total is sqrt(sum_b S/N_b^2) over the bins with a value.
"""

import matplotlib.pyplot as plt
import glob
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Union

import h5py
import numpy as np

from ...utils.helpers.formatting import (
    build_astrophysical_sources_to_use_title,
    ensure_plot_title_context,
)
from ...utils.helpers.hdf5_io import (
    BIN_WAVEL_CEN_KEY,
    BIN_WAVEL_HI_KEY,
    BIN_WAVEL_LO_KEY,
    ELECTRONS_KEY,
    EXTRACTED_BINNED_ERROR_ANALYTIC_KEY,
    EXTRACTED_BINNED_KEY,
    _extracted_group_name,
)
from ...utils.helpers.keys import (
    canonical_dc_rate,
    canonical_qe,
    hdf5_path_matches_qe,
    parse_angle_from_hdf5_path,
)
from ...utils.helpers.output_dirs import SNR, output_dir
from ...utils.loader import config_getboolean
from ...utils.types import ConfigLike
from ...viz.snr import plot_snr_vs_wavelength
from ..instrumental.wavel_solution import rebin_columns_to_wavel_bins
from .s2n_cube import S2NCube, _config_to_dict, save_s2n_cube

logger = logging.getLogger(__name__)

# the chopped signal: CHOP_CHANNELS[0] - CHOP_CHANNELS[1]
CHOP_CHANNELS = ("output_3_dark", "output_4_dark")
# components whose name starts with this are the planet signal
PLANET_PREFIX = "exoplanet"


def read_chopped_time_series(read_dir: str, qe: float) -> dict:
    """
    Read every angle_*_qe_<qe>.hdf5 file in read_dir (sorted by angle) and stack the
    chopped-output time series, in electrons, binned into the wavelength solution's
    bins.

    Returns:
        dc_rates                (n_dc,) dark-current values (e-/pix/s)
        wavel_lo, wavel_cen, wavel_hi  (n_bins,) um
        angle_deg               (n_times,) angle of each readout
        planet_components       names of the planet components
        measured[ch]            (n_dc, n_times, n_bins) e-: the measured (noisy)
                                spectrum of each chopped channel
        error_analytic[ch]      same shape: its analytic 1-sigma
        planet[ch]              same shape: the planet's noiseless expected signal
    """
    qe = canonical_qe(qe)
    group_name = _extracted_group_name(qe)
    hdf5_files = [
        f
        for f in glob.glob(os.path.join(read_dir, "angle_*.hdf5"))
        if hdf5_path_matches_qe(f, qe)
    ]
    hdf5_files = sorted(hdf5_files, key=parse_angle_from_hdf5_path)
    if not hdf5_files:
        raise FileNotFoundError(f"No angle_*.hdf5 files for QE {qe:04.2f} in {read_dir}")

    measured: Dict[str, list] = {ch: [] for ch in CHOP_CHANNELS}
    error_an: Dict[str, list] = {ch: [] for ch in CHOP_CHANNELS}
    planet: Dict[str, list] = {ch: [] for ch in CHOP_CHANNELS}
    angle_deg: list = []
    planet_components: List[str] = []
    geometry: dict = {}
    for hdf5_file in hdf5_files:
        with h5py.File(hdf5_file, "r") as handle:
            if group_name not in handle:
                raise KeyError(f"{hdf5_file} has no group {group_name}")
            group = handle[group_name]
            if not geometry:
                geometry = {
                    "dc_rates": np.atleast_1d(np.asarray(group["dc_rates"], dtype=float)),
                    "col_lo": np.asarray(group["lower_edge"], dtype=float),
                    "col_hi": np.asarray(group["upper_edge"], dtype=float),
                    "wavel_lo": np.asarray(group[BIN_WAVEL_LO_KEY], dtype=float),
                    "wavel_cen": np.asarray(group[BIN_WAVEL_CEN_KEY], dtype=float),
                    "wavel_hi": np.asarray(group[BIN_WAVEL_HI_KEY], dtype=float),
                }
            n_read = int(group.attrs["n_readouts"])
            angle_deg.extend([float(group.attrs["angle_deg"])] * n_read)
            for ch in CHOP_CHANNELS:
                e_group = group[ch][ELECTRONS_KEY]
                for key in (EXTRACTED_BINNED_KEY, EXTRACTED_BINNED_ERROR_ANALYTIC_KEY):
                    if key not in e_group:
                        raise KeyError(f"{hdf5_file}: no {ch}/{ELECTRONS_KEY}/{key}")
                measured[ch].append(np.asarray(e_group[EXTRACTED_BINNED_KEY]))
                error_an[ch].append(
                    np.asarray(e_group[EXTRACTED_BINNED_ERROR_ANALYTIC_KEY])
                )
                names = [
                    k
                    for k in e_group
                    if not k.startswith("__") and k.startswith(PLANET_PREFIX)
                ]
                if not names:
                    raise KeyError(
                        f"{hdf5_file}: {ch} has no planet component (name starting "
                        f"with {PLANET_PREFIX!r}); the S/N needs the planet signal"
                    )
                planet_components = sorted(set(planet_components) | set(names))
                per_column = sum(np.asarray(e_group[k], dtype=float) for k in names)
                binned, _, _ = rebin_columns_to_wavel_bins(
                    per_column,
                    geometry["col_lo"],
                    geometry["col_hi"],
                    geometry["wavel_lo"],
                    geometry["wavel_hi"],
                )
                planet[ch].append(binned)

    return {
        "dc_rates": geometry["dc_rates"],
        "wavel_lo": geometry["wavel_lo"],
        "wavel_cen": geometry["wavel_cen"],
        "wavel_hi": geometry["wavel_hi"],
        "angle_deg": np.asarray(angle_deg),
        "planet_components": planet_components,
        # stack the angles along the readout (time) axis
        "measured": {ch: np.concatenate(v, axis=1) for ch, v in measured.items()},
        "error_analytic": {ch: np.concatenate(v, axis=1) for ch, v in error_an.items()},
        "planet": {ch: np.concatenate(v, axis=1) for ch, v in planet.items()},
    }


def chopped(series: dict, i_dc: int) -> dict:
    """The chopped (CHOP_CHANNELS[0] - CHOP_CHANNELS[1]) time series of one DC slice:
    {"measured", "planet": (n_times, n_bins) e-, "variance_analytic": (n_times,
    n_bins) e-^2}."""
    ch_a, ch_b = CHOP_CHANNELS
    return {
        "measured": series["measured"][ch_a][i_dc] - series["measured"][ch_b][i_dc],
        "planet": series["planet"][ch_a][i_dc] - series["planet"][ch_b][i_dc],
        "variance_analytic": series["error_analytic"][ch_a][i_dc] ** 2
        + series["error_analytic"][ch_b][i_dc] ** 2,
    }


def analytic_snr_per_bin(
    planet_chopped: np.ndarray, variance_analytic: np.ndarray
) -> np.ndarray:
    """
    Matched-filter S/N per wavelength bin of the known chopped planet signal against
    the analytic noise: sqrt(sum_t P(t)^2 / sigma^2(t)).

    Args:
        planet_chopped: (n_times, n_bins) e-, noiseless chopped planet signal
        variance_analytic: (n_times, n_bins) e-^2, analytic variance of the chopped
            measurement

    Returns (n_bins,): NaN for bins without a finite signal or with zero variance
    (e.g. noiseless runs).
    """
    planet_chopped = np.asarray(planet_chopped, dtype=float)
    variance_analytic = np.asarray(variance_analytic, dtype=float)
    good = (
        np.isfinite(planet_chopped)
        & np.isfinite(variance_analytic)
        & (variance_analytic > 0)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        terms = np.where(good, planet_chopped**2 / variance_analytic, 0.0)
    snr = np.sqrt(terms.sum(axis=0))
    return np.where(good.any(axis=0), snr, np.nan)


def empirical_snr_per_bin(
    measured_chopped: np.ndarray,
    planet_chopped: np.ndarray,
    angle_deg: np.ndarray,
) -> np.ndarray:
    """
    STUB: the S/N per wavelength bin measured from the noisy chopped time series
    (the final data product). To be written.

    Args:
        measured_chopped: (n_times, n_bins) e-, the measured chopped signal
            (output_3_dark - output_4_dark, each extracted from its noisy true
            readout); every noise source drawn on the detector frames is in it
        planet_chopped: (n_times, n_bins) e-, the noiseless chopped planet signal
            (e.g. a template for a matched filter)
        angle_deg: (n_times,) rotation angle of each readout

    Returns (n_bins,) S/N; for now all NaN.
    """
    ## ## TODO: measure the S/N from measured_chopped (no analytic noise terms)
    logger.warning(
        "empirical_snr_per_bin is a stub: the empirical S/N (the final data product) "
        "is NaN until it is written; see the analytic check (snr_analytic)"
    )
    return np.full(np.shape(measured_chopped)[-1], np.nan)


def total_snr(snr_per_bin: np.ndarray) -> float:
    """sqrt(sum_b S/N_b^2) over the bins with a finite value (NaN if none)."""
    finite = np.isfinite(snr_per_bin)
    if not finite.any():
        return float("nan")
    return float(np.sqrt(np.sum(snr_per_bin[finite] ** 2)))


def _build_base_title(
    *,
    dc_qe_str: str,
    snr_tot: float,
    snr_tot_analytic: float,
    n_angles_cfg: int,
    n_int_per_angle: int,
    n_int_total: float,
) -> str:
    return (
        f"SNR for {dc_qe_str}  |  SNR_tot = {snr_tot:.4g} (analytic check "
        f"{snr_tot_analytic:.4g})  |  N_angles = {n_angles_cfg}  |  N_int_per_angle = "
        f"{n_int_per_angle}  |  N_int tot = {n_int_total} sec"
    )


def build_s2n_cube_from_hdf5(read_dir: str, config: ConfigLike) -> S2NCube:
    """
    Read the angle HDF5 files (record_info_at_angle_and_qe) of [detector]
    quantum_efficiency and assemble the S/N on a (wavelength bin, DC, QE) cube: the
    empirical S/N (cube.snr; the final data product) and the analytic check
    (cube.snr_analytic).
    """
    ensure_plot_title_context(config)
    qe = canonical_qe(float(config["detector"]["quantum_efficiency"]))
    series = read_chopped_time_series(read_dir, qe)
    logger.info(
        "S/N: chopped %s - %s; planet signal = %s; %d readouts",
        *CHOP_CHANNELS,
        " + ".join(series["planet_components"]),
        series["angle_deg"].size,
    )

    t_int_frame = float(config["observation"]["t_int_frame"])
    n_angles_cfg = int(float(config["observation"]["N_angles"]))
    n_int_per_angle = int(float(config["observation"]["N_int_per_angle"]))
    n_int_total = n_angles_cfg * n_int_per_angle * t_int_frame

    dark_current = np.array([canonical_dc_rate(v) for v in series["dc_rates"]])
    n_bins = series["wavel_cen"].size
    snr = np.full((n_bins, dark_current.size, 1), np.nan)
    snr_analytic = np.full_like(snr, np.nan)
    snr_tot = np.full((dark_current.size, 1), np.nan)
    snr_tot_analytic = np.full_like(snr_tot, np.nan)
    base_titles = np.empty((dark_current.size, 1), dtype=object)

    for i_dc, dc_val in enumerate(dark_current):
        chop = chopped(series, i_dc)
        snr[:, i_dc, 0] = empirical_snr_per_bin(
            chop["measured"], chop["planet"], series["angle_deg"]
        )
        snr_analytic[:, i_dc, 0] = analytic_snr_per_bin(
            chop["planet"], chop["variance_analytic"]
        )
        if np.all(np.isnan(snr_analytic[:, i_dc, 0])):
            logger.warning(
                "Analytic S/N is NaN in every bin for DC %s (no analytic noise: are "
                "shot_noise / read_noise off?)",
                dc_val,
            )
        snr_tot[i_dc, 0] = total_snr(snr[:, i_dc, 0])
        snr_tot_analytic[i_dc, 0] = total_snr(snr_analytic[:, i_dc, 0])
        dc_qe_str = f"dc_{dc_val:06.3f}_qe_{qe:04.2f}"
        base_titles[i_dc, 0] = _build_base_title(
            dc_qe_str=dc_qe_str,
            snr_tot=snr_tot[i_dc, 0],
            snr_tot_analytic=snr_tot_analytic[i_dc, 0],
            n_angles_cfg=n_angles_cfg,
            n_int_per_angle=n_int_per_angle,
            n_int_total=n_int_total,
        )
        logger.info(
            "SNR_tot for %s: empirical %s; analytic check %s",
            dc_qe_str,
            snr_tot[i_dc, 0],
            snr_tot_analytic[i_dc, 0],
        )

    return S2NCube(
        snr=snr,
        wavelength=series["wavel_cen"],
        wavel_bin_width=series["wavel_hi"] - series["wavel_lo"],
        wavel_bin_edges=np.append(series["wavel_lo"], series["wavel_hi"][-1]),
        dark_current=dark_current,
        qe=np.array([qe]),
        snr_tot=snr_tot,
        base_titles=base_titles,
        title_context=ensure_plot_title_context(config),
        sources_context=build_astrophysical_sources_to_use_title(config),
        read_dir=str(read_dir),
        n_angles=n_angles_cfg,
        n_int_per_angle=n_int_per_angle,
        t_int_frame=t_int_frame,
        n_int_total=n_int_total,
        config=_config_to_dict(config),
        snr_analytic=snr_analytic,
        snr_tot_analytic=snr_tot_analytic,
    )


def calculate_s2n_post_rotation(
    read_dir: Union[str, Path],
    config: ConfigLike,
    *,
    save_cube_path_stem: Optional[str] = None,
) -> S2NCube:
    """
    Calculate the S/N of the chopped dark outputs (empirical, plus the analytic
    check) and optionally save an S/N cube.

    Args:
        read_dir: dir containing the angle HDF5 files
        config: configuration dictionary
        save_cube_path_stem: optional directory for the saved cube (.hdf5 / .pkl);
            S/N plots (and, by convention, the cube) belong in this run's
            products_snr/ directory (``output_dir(config, "snr")``)

    With [tasks] print_fyi_plots, writes per DC value
    {snr}SNR_vs_wavelength_<dc_qe>_... .png (empirical; only if it has values) and
    {snr}SNR_analytic_check_vs_wavelength_<dc_qe>_... .png.

    Returns:
        S2NCube with axes (wavelength, dark_current, qe)
    """
    cube = build_s2n_cube_from_hdf5(str(read_dir), config)

    plot = config_getboolean(config, "tasks", "print_fyi_plots", default=False)

    for i_dc, dc_val in enumerate(cube.dark_current):
        for i_qe, qe_val in enumerate(cube.qe):
            dc_qe_str = f"dc_{dc_val:06.3f}_qe_{qe_val:04.2f}"
            print(
                f"SNR_tot for {dc_qe_str}: {cube.snr_tot[i_dc, i_qe]} (analytic check "
                f"{cube.snr_tot_analytic[i_dc, i_qe]})"
            )
            if not plot:
                continue
            suffix = (
                f"{dc_qe_str}_Nang_{cube.n_angles}_Nintpa_{cube.n_int_per_angle}"
                f"_Ninttot_{cube.n_int_total}.png"
            )
            for name, values in (
                ("SNR_vs_wavelength_", cube.snr[:, i_dc, i_qe]),
                ("SNR_analytic_check_vs_wavelength_", cube.snr_analytic[:, i_dc, i_qe]),
            ):
                if not np.any(np.isfinite(values)):
                    continue
                plot_snr_vs_wavelength(
                    values,
                    cube.wavel_bin_edges,
                    str(cube.base_titles[i_dc, i_qe]),
                    config,
                    output_dir(config, SNR) + name + suffix,
                )

    if save_cube_path_stem is not None:
        qe_val = float(config["detector"]["quantum_efficiency"])
        file_name_s2n_cube = f"{save_cube_path_stem}/qe_{qe_val:04.2f}_s2n_cube.hdf5"
        save_s2n_cube(cube, output_path=file_name_s2n_cube, file_format="both")

    return cube
