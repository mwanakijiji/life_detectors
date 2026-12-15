#!/usr/bin/env python3
"""
Batch processing script for Life Detectors package.

This script allows you to run multiple calculations with different n_int values
and save the results as FITS files with different names.

Every run writes into a fresh output tree (modules/utils/helpers/output_dirs.py):

    <[dirs] save_s2n_data_unique_dir>/run_<YYYYMMDDHHMMSS>/[<planet folder>/]
        fyi_plots/                 {fyi}       FYI plots (only if plotting)
        intermediate/              {int}       intermediate FITS, HDF5, text files
        products_counts_vs_time/   {counts}    extracted cubes + 2D counts FITS/plots
        products_snr/              {snr}       S/N cubes and plots

When the job is finished, a copy of the log file is placed in the run_<...>/ root.

Comment convention at each call below:
    # ( what the call does / what it returns or modifies )
    # FYI out: files, plots and log lines it writes, for checking that step
    #          ({fyi}, {int}, {counts}, {snr} = the run's subdirectories above;
    #          "plot only" = written only if [tasks] print_fyi_plots / plot=True)
"""

import matplotlib.pyplot as plt
import configparser
import copy
import logging
import multiprocessing
import os
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

import astropy.units as u
import numpy as np
import pandas as pd
import yaml
import ipdb

from modules import peek, peek_fits, show  # noqa: F401  (debug helpers, for ipdb)
from modules.core import astrophysical
from modules.core.calculator.extracted_cube import (
    assemble_binned_photoelectron_cubes,
    assemble_extracted_spectra_cubes,
    read_binned_photoelectron_cube,
)

from modules.core.calculator.snr_from_hdf5 import calculate_s2n_post_rotation
from modules.core.instrumental.channels import FITS_CHANNEL_NAMES
from modules.core.instrumental.effects import reset_each_angle_from_config
from modules.core.instrumental.pipeline import InstrumentDepTerms
from modules.core.instrumental.transmission import _FIELD_CHUNK_ELEMENTS
from modules.core.planet_spectrum_provider import (
    BlackbodyFromParamsGenerator,
    PopulationSpectrumProvider,
    PSGSpectrumGenerator,
    SingleModelFileProvider,
)
from modules.utils import loader, validator
from modules.utils.helpers.config_ops import (
    _normalize_output_root,
    apply_output_root_override,
    apply_smoke_test_overrides,
    get_sweep_range,
    modify_config_file_pl_system_params,
    modify_config_file_sweep,
    smoke_test_enabled,
    smoke_test_limits,
)
from modules.utils.helpers.formatting import ensure_plot_title_context
from modules.utils.helpers.wavelengths import incident_cube_wavelengths
from modules.utils.helpers.aperture_array import check_baselines
from modules.utils.helpers.hdf5_io import record_info_at_angle_and_qe
from modules.utils.helpers.keys import (
    format_angle_qe_fits_readouts_name,
    format_qe_fits_effects_full_example_name,
    format_qe_fits_full_example_name,
)
from modules.utils.helpers.output_dirs import (
    COUNTS_TIME,
    FYI,
    INTERMEDIATE,
    OUTPUT_SUBDIRS,
    SNR,
    assert_no_previous_outputs,
    fyi_plot_path,
    make_run_root,
    output_dir,
    with_timestamp_prefix,
)
from modules.utils.helpers.spectra import (
    compute_collecting_area_m2,
    create_sample_data,
    merge_psg_spectra_to_planet_population,
)
from modules.viz.spectra import plot_planet_population_sample
from modules.viz.time_series import (
    counts_vs_time_file_name,
    counts_vs_time_products_for_cubes,
    plot_binned_photoelectron_cube,
)

# Module-level logger so it's available everywhere in this file
logger = logging.getLogger(__name__)



def _effects_full_example_every_n_angles(config) -> int:
    """[tasks] effects_full_example_every_n_angles: the full-frame true readout +
    effect maps example is written at angles 0, N, 2N, ... (default 10; 0: never)."""
    n = config.getint("tasks", "effects_full_example_every_n_angles", fallback=10)
    if n < 0:
        raise ValueError("[tasks] effects_full_example_every_n_angles must be >= 0")
    return n

from modules import peek  # noqa: F401  (debug helper, for use at ipdb breakpoints)

def _new_run_root_if_generating(
    config: configparser.ConfigParser | dict, output_root: Optional[str]
) -> Optional[str]:
    """
    Return the output root to use for a run: a fresh run_<YYYYMMDDHHMMSS>/ tree
    under ``output_root`` (or, if None, under [dirs] save_s2n_data_unique_dir) when
    simulations are generated; otherwise ``output_root`` unchanged (an S/N-only run
    reads an existing run's tree, so its root must be given in the config or as
    output_root).
    """
    if not loader.config_getboolean(config, "tasks", "generate_sims", default=False):
        return output_root
    base = output_root or str(config["dirs"]["save_s2n_data_unique_dir"])
    return make_run_root(base)


@dataclass
class _AngleRunContext:
    """Read-only state shared by every angle of one run_single_calculation call
    (each angle works on its own copies of the mutable parts; see
    _process_one_angle)."""

    config: configparser.ConfigParser
    instrument_dep_terms: InstrumentDepTerms
    sources_astroph_pristine: dict
    astro_scene_perfect_no_screen: dict
    qe: float
    override_stellar_mask: bool
    plot: bool
    run_limits: dict


# state of an angle worker process, set once per worker by _init_angle_worker
_WORKER_CONTEXT: Optional[_AngleRunContext] = None


class _AnglePrefixFilter(logging.Filter):
    """Prefix log messages from an angle worker with the angle being simulated, so
    interleaved lines from parallel workers can be told apart."""

    def __init__(self) -> None:
        super().__init__()
        self.angle_deg: Optional[float] = None

    def filter(self, record: logging.LogRecord) -> bool:
        # a record passes through every handler; prefix it only once
        if self.angle_deg is not None and not getattr(record, "_angle_prefixed", False):
            record.msg = f"[angle {self.angle_deg:06.2f}] {record.msg}"
            record._angle_prefixed = True
        return True


_ANGLE_LOG_FILTER = _AnglePrefixFilter()


def _limit_blas_threads(n_threads: int) -> None:
    """Cap the BLAS/OpenMP threads of this process (avoids oversubscribing the CPUs
    when several worker processes each run multithreaded numpy)."""
    try:
        import mkl  # pylint: disable=import-outside-toplevel

        mkl.set_num_threads(n_threads)
        return
    except ImportError:
        pass
    try:
        # pylint: disable-next=import-outside-toplevel
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=n_threads)
    except ImportError:
        logger.debug(
            "Neither mkl-service nor threadpoolctl is installed; BLAS threads of "
            "worker processes are not capped"
        )


def _init_angle_worker(ctx: _AngleRunContext, log_files: List[str]) -> None:
    """Initializer of each angle worker process: keep the shared context, cap BLAS
    threads, and log to the same file(s) as the parent."""
    global _WORKER_CONTEXT  # pylint: disable=global-statement
    _WORKER_CONTEXT = ctx
    _limit_blas_threads(1)

    root = logging.getLogger()
    # forked workers inherit the parent's handlers; spawned ones start with none
    if not any(loader.writes_to_log_file(h) for h in root.handlers):
        formatter = logging.Formatter(loader.LOG_FORMAT)
        handlers: List[logging.Handler] = [logging.StreamHandler()]
        handlers += [logging.FileHandler(f, mode="a") for f in log_files]
        for handler in handlers:
            handler.setFormatter(formatter)
            root.addHandler(handler)
        root.setLevel(logging.INFO)
    for handler in root.handlers:
        handler.addFilter(_ANGLE_LOG_FILTER)


def _run_angle_in_worker(i_angle: int, angle_deg: float) -> tuple[float, float]:
    """Task run in an angle worker: simulate one angle; return (angle, seconds)."""
    _ANGLE_LOG_FILTER.angle_deg = float(angle_deg)
    time_0 = time.time()
    _process_one_angle(_WORKER_CONTEXT, i_angle, angle_deg)
    return float(angle_deg), time.time() - time_0


def _n_cpus_from_config(config: configparser.ConfigParser) -> int:
    """[compute] n_cpus: number of worker processes for the angle loop (default 1 =
    serial, in this process); capped at the number of CPUs of this machine."""
    n_cpus = config.getint("compute", "n_cpus", fallback=1)
    if n_cpus < 1:
        logger.warning("[compute] n_cpus = %d is < 1; running serially", n_cpus)
        return 1
    n_available = os.cpu_count() or 1
    if n_cpus > n_available:
        logger.warning(
            "[compute] n_cpus = %d exceeds the %d CPUs of this machine; using %d",
            n_cpus,
            n_available,
            n_available,
        )
        return n_available
    return n_cpus


def _mp_start_method_from_config(config: configparser.ConfigParser) -> str:
    """[compute] mp_start_method, default fork where available (workers share the
    parent's arrays copy-on-write) except on macOS (fork is unsafe there), else
    spawn (the context is pickled to each worker once)."""
    available = multiprocessing.get_all_start_methods()
    default = "fork" if "fork" in available and sys.platform != "darwin" else "spawn"
    method = config.get("compute", "mp_start_method", fallback=default).strip()
    if method not in available:
        logger.warning(
            "[compute] mp_start_method = %r is not available here (%s); using %r",
            method,
            available,
            default,
        )
        return default
    return method


def _available_memory_bytes() -> Optional[int]:
    """MemAvailable from /proc/meminfo (Linux), or None if unknown."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as file:
            for line in file:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _warn_if_workers_exceed_memory(ctx: _AngleRunContext, n_workers: int) -> None:
    """Log a rough per-worker memory estimate for one angle, and warn if n_workers of
    them would not fit in the available memory. Estimate: the transmission-screen
    cube (6 slices) and its ~0.3 GB work buffer, plus, only if plot (full post-screen
    cubes kept), ~12 cube-sized arrays per scene source (post-screen and
    post-aperture cubes for 4 outputs, and temporaries). Calibrated on serial runs
    (n_pix = 1001, 100 wavelengths, 2 sources, polychromatic: ~24 GB peak with the
    full cubes, ~8 GB without, including the scene shared by all workers)."""
    n_pix = int(ctx.config["onsky_scene"]["n_pix"])
    n_wavel = int(incident_cube_wavelengths(ctx.config).size)
    polychromatic = (
        str(ctx.config["telescope"].get("transmission_wavel_m", "11e-6")).strip()
        == "polychromatic"
    )
    n_sources = max(1, len(ctx.astro_scene_perfect_no_screen))
    cube_bytes = 8 * n_pix * n_pix * n_wavel
    screen_bytes = 6 * 8 * n_pix * n_pix * (n_wavel if polychromatic else 1)
    work_buffer_bytes = 16 * min(_FIELD_CHUNK_ELEMENTS, n_pix * n_pix * n_wavel)
    per_worker = screen_bytes + work_buffer_bytes
    if ctx.plot:
        per_worker += 12 * n_sources * cube_bytes
    available = _available_memory_bytes()
    logger.info(
        "Estimated memory per angle worker: ~%.1f GB (x %d workers = ~%.1f GB; "
        "available: %s)",
        per_worker / 1e9,
        n_workers,
        n_workers * per_worker / 1e9,
        f"{available / 1e9:.1f} GB" if available is not None else "unknown",
    )
    if available is not None and n_workers * per_worker > available:
        logger.warning(
            "[compute] n_cpus = %d workers may need more memory than is available "
            "(~%.1f GB vs %.1f GB); consider n_cpus <= %d",
            n_workers,
            n_workers * per_worker / 1e9,
            available / 1e9,
            max(1, int(available // per_worker)),
        )


def _run_angles(ctx: _AngleRunContext, angles_deg: np.ndarray) -> None:
    """
    Simulate every angle (_process_one_angle): serially in this process if
    [compute] n_cpus = 1, else on a pool of n_cpus worker processes (each angle
    writes its own files, so the order does not matter). A failure in any angle is
    raised here, after the pending angles are cancelled.

    With [detector_systematics_switchboard] reset_each_angle = False the angles always run
    serially, so detector-effect state (e.g. persistence) carries from one angle
    into the next.
    """
    n_workers = min(_n_cpus_from_config(ctx.config), len(angles_deg))
    if n_workers > 1 and not reset_each_angle_from_config(ctx.config):
        logger.warning(
            "[detector_systematics_switchboard] reset_each_angle = False: running the %d angles "
            "serially (not on %d workers) so detector-effect state carries over",
            len(angles_deg),
            n_workers,
        )
        n_workers = 1
    if n_workers <= 1:
        for i_angle, angle_deg in enumerate(angles_deg):
            _process_one_angle(ctx, i_angle, angle_deg)
        return

    start_method = _mp_start_method_from_config(ctx.config)
    logger.info(
        "Simulating %d angles on %d worker processes (start method %r)",
        len(angles_deg),
        n_workers,
        start_method,
    )
    _warn_if_workers_exceed_memory(ctx, n_workers)
    log_files = [
        h.baseFilename
        for h in logging.getLogger().handlers
        if loader.writes_to_log_file(h)
    ]
    time_0 = time.time()
    pool = ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=multiprocessing.get_context(start_method),
        initializer=_init_angle_worker,
        initargs=(ctx, log_files),
    )
    try:
        futures = [
            pool.submit(_run_angle_in_worker, i_angle, angle_deg)
            for i_angle, angle_deg in enumerate(angles_deg)
        ]
        for n_done, future in enumerate(as_completed(futures), start=1):
            angle_deg, seconds = future.result()  # re-raises a worker's exception
            logger.info(
                "Angle %.2f deg done in %.1f s (%d/%d)",
                angle_deg,
                seconds,
                n_done,
                len(angles_deg),
            )
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    logger.info(
        "All %d angles done in %.1f s on %d workers",
        len(angles_deg),
        time.time() - time_0,
        n_workers,
    )


def _process_one_angle(ctx: _AngleRunContext, i_angle: int, angle_deg: float) -> None:
    """
    Simulate one rotation angle of the transmission screens: screens -> aperture ->
    detector -> readouts -> extraction, writing this angle's readout FITS and HDF5
    file. Angles are independent of each other (all mutable pipeline state is reset
    at the start), so they can run in any order, in this process or in worker
    processes (see _run_angles).
    """
    config = ctx.config
    instrument_dep_terms = ctx.instrument_dep_terms
    sources_astroph_pristine = ctx.sources_astroph_pristine
    astro_scene_perfect_no_screen = ctx.astro_scene_perfect_no_screen
    qe = ctx.qe
    override_stellar_mask = ctx.override_stellar_mask
    plot = ctx.plot
    run_limits = ctx.run_limits


    # Reset mutable pipeline state
    instrument_dep_terms.sources_astroph = copy.deepcopy(
        sources_astroph_pristine
    )
    instrument_dep_terms.prop_dict = (
        {}
    )  # dict to hold astrophysical terms as propagated through the instrument

    # reset the OutputChannel objects for this new angle
    for ch in instrument_dep_terms.output_channels.values():
        ch.angle_deg = angle_deg
        ch.astroph_signal.clear()
        ch.readout_frames.clear()
        ch.subsidiary_spectra_adu.clear()
        ch.extracted_spectra_adu = {}
        ch.extracted_error_adu = None
        ch.extracted_vark_adu2 = None
        ch.sim_truth_adu = {}
        ch.extracted_readout_adu = None
    instrument_dep_terms.true_readout_file_names = {}
    instrument_dep_terms.subsidiary_spectra_adu = {}
    instrument_dep_terms.extracted_spectra_adu = {}
    for effect in instrument_dep_terms.detector_effects:
        # ( starts the angle: clears effect state, e.g. persistence history, unless
        #   [detector_systematics_switchboard] reset_each_angle = False; re-seeds the effect's
        #   random streams for this angle; nothing written )
        effect.begin_angle(i_angle)

    # generate the transmission screens specific to this angle (one per output)
    logger.info("Generating transmission screens ... ")
    # ( returns TransmissionScreens: one screen per output, looked up by name
    #   ("output_1_bright", ..., "output_4_dark"; plus the "yy" / "xx" sky
    #   coordinates), each (n_pix, n_pix), or (n_wavel, n_pix, n_pix) if
    #   [telescope] transmission_wavel_m = polychromatic (one screen per
    #   wavelength of the scene cubes); tagged with angle_deg, which
    #   pass_through_transmission_screens checks )
    # ( screens from the aperture-array YAML phases, normalised, rotated by
    #   angle_deg (exactly, by rotating the aperture positions); dark outputs
    #   get a small manual stellar mask if override_stellar_mask )
    # FYI out: log "Normalized transmission instrument response ...",
    #          "Star is manually being nulled to ... on output_3/4_dark";
    #          plot only:
    #          {int}transmission_instrument_response_angle_<angle>.fits
    #          (HDUs OUTPUT_1_BRIGHT, OUTPUT_2_BRIGHT, OUTPUT_3_DARK,
    #          OUTPUT_4_DARK (cubes if polychromatic), YY_ARCSEC, XX_ARCSEC,
    #          each with QUANTITY and BUNIT, and a WAVELENGTH table if
    #          polychromatic; PRIMARY header ANGLE, WAVEL_M, NWAVEL, NORMALIZ,
    #          STARMASK) and {int}differential_dark_angle_<angle>.fits
    #          (output 3 - 4); log "Saved transmission instrument responses ..."
    transmission_wavel = str(
        config["telescope"].get("transmission_wavel_m", "11e-6")
    ).strip()
    transmission_screens = (
        instrument_dep_terms.generate_instrument_transmission(
            wavel_m = (
                transmission_wavel
                if transmission_wavel == "polychromatic"
                else float(transmission_wavel)
            ),
            override_stellar_mask = override_stellar_mask,
            angle_deg = angle_deg,
            plot = plot,
        )
    )

    # pass astrophysical scene through transmission screens
    logger.info("Passing astrophysical flux through transmission screens ...")
    # ( updates instrument_dep_terms.sources_astroph in place )
    # ( adds per source, per output: "flux_cube_post_screen_ph_sec_m2_um"
    #   (scene x screen) and "flux_integrated_post_screen_ph_sec_m2_um"
    #   (summed over the sky) )
    # ( the full scene x screen cubes are kept only if plot; otherwise they are
    #   stored already summed over the sky, shape (n_wavel, 1, 1), which is all
    #   the later steps need, and saves ~12 full-size cubes of memory per source )
    # FYI out: log "Flux of <source> passed through transmission screen <out>";
    #          plot only, per source:
    #          {fyi}flux_of_<source>_passed_through_transmission_screens
    #          _angle_<angle>.png and
    #          {fyi}source_transmission_map_triptych_<source>_angle_<angle>
    #          _output_<out>.png (x4, wavelength slice 15); plus
    #          {fyi}photoelectrons_all_sources_pre_aperture.png
    instrument_dep_terms.pass_through_transmission_screens(
        fyi_angle = angle_deg,
        source_dict_pre_screen = astro_scene_perfect_no_screen,
        transmission_screens = transmission_screens,
        plot = plot,
        keep_sky_cubes = plot,
    )
    # the screens are no longer needed for this angle; free them before the next
    # stages allocate
    del transmission_screens

    # Pass through telescope aperture
    # output units: photons/sec/etc.
    logger.info(
        "Passing through telescope aperture (incl. telescope throughput)..."
    )
    # ( fills instrument_dep_terms.prop_dict[source] with
    #   "flux_cube_post_screen_post_aperture_ph_sec_um" = eta_t x collecting
    #   area x post-screen cube, per output (ph/s/m^2/um -> ph/s/um) )
    # FYI out: log "Passed astrophysical flux through telescope aperture...";
    #          plot only, per output:
    #          {fyi}flux_all_sources_post_screen_pre_aperture_<out>.png,
    #          {fyi}flux_all_sources_post_screen_post_aperture_<out>.png,
    #          {fyi}poster_post_aperture_flux_<out>.pdf
    instrument_dep_terms.pass_through_aperture(plot=plot)

    # Pass from aperture to detector
    logger.info("Passing from aperture to detector...")
    # ( adds each enabled instrument background as its own prop_dict entry,
    #   spread uniformly over the sky plane (telescope_thermal is zeros for
    #   now) )
    # FYI out: log "Added instrument background '<name>' into post-aperture
    #          beam"; WARNING if prop_dict is empty;
    #          plot only: {fyi}beam_to_detector_angle_<angle>.png (one
    #          panel per output: sky-summed ph/s/um of each source (solid),
    #          each instrument background (dashed) and the total, plus the
    #          band-integrated background fraction of the total)
    instrument_dep_terms.pass_from_aperture_to_detector(plot=plot)

    # disperse astrophysical signals (i.e., update the
    # OutputChannel objects; note that input astrophysical signals should still
    # be photons, not electrons)
    # output units:
    #   ph/sec/um
    #   ph/sec/wavel_bin
    #   ph/sec/pix
    logger.info("Dispersing spectral signals ...")
    # ( per channel, using the footprint set by define_dispersion above: sums
    #   each source over the sky, rebins onto the channel's wavelength bins,
    #   applies QE, and stores channel.astroph_signal[source] (per um, per
    #   bin, per pixel, n_pix_per_wavel_bin) )
    # FYI out: log "Dispersing signals on detector for <channel>",
    #          "Number of frames at this angle position: ...";
    #          plot only, per channel:
    #          {int}astro_ph_sec_pixel_<channel>_angle_<angle>.csv (ph/s/pix
    #          per source + cumulative) and
    #          {fyi}astro_ph_sec_pixel_<channel>_angle_<angle>.pdf
    instrument_dep_terms.disperse_astro_signals(plot=plot)

    # expose 2D detector frames per readout and apply detector effects
    logger.info(
        "Exposing detector to science signal and stamping detector effects to readout frames ..."
        )
    # ( per channel and readout ([observation] N_int_per_angle): exposes the
    #   detector for t_int_frame (the noiseless dispersed signal), then, once per
    #   [detector] dark-current value, runs every effect switched on in
    #   [detector_systematics_switchboard], in signal-chain order: dark charge, systematics,
    #   the shot-noise (Poisson) and read-noise (Gaussian) draws, ... (DetectorFrames:
    #   per-component expectations source_e, systematics_e (incl. dark), total_e, and
    #   the realization measured_e; plus time_s / angle_index / readout_index /
    #   dc_index / wavel_um); stores channel.readout_frames[i_dc][i_readout] )
    # FYI out: log "Applied <n> detector effect(s) (<names>) over <n> readout(s) x
    #          <n> dark-current value(s) for <channel>"
    instrument_dep_terms.expose_plus_detector_effects(angle_index=i_angle)

    # write the detector readouts to FITS (one HDU per output channel):
    # a cutout around the spectral trace at every angle, plus one full-frame
    # per-source example (first angle) and full-frame effect maps (every
    # [tasks] effects_full_example_every_n_angles-th angle), unless switched off (e.g. smoke tests)
    save_dir = output_dir(config, INTERMEDIATE)
    header_cards = {"ANGLE": float(angle_deg), "QE": float(qe)}
    if i_angle == 0 and run_limits["write_full_frame_example"]:
        full_example_file_name = save_dir + format_qe_fits_full_example_name(
            qe, angle_deg
        )
        logger.info(
            "Writing full-frame example readouts to %s ...",
            full_example_file_name,
        )
        # ( writes the full detector frames (first angle only); HDUs CH1BR,
        #   CH2BR, CH3DK, CH4DK, each (n_dc, n_components, n_readouts, ny, nx)
        #   noiseless expectations in ADU; header NDC, DC0.., COMP0.., GAIN,
        #   TFRAME, ANGLE, QE )
        # FYI out: {int}perfect_astro_sig_readout_full_example_qe_<qe>_angle_<angle>.fits;
        #          log "Wrote detector readouts to ..." (+ size, below)
        instrument_dep_terms.write_detector_readouts(
            full_example_file_name, header_cards=header_cards, cutout=False
        )
        size_str = (
            f"{os.path.getsize(full_example_file_name) / 1e6:.1f} MB"
            if os.path.exists(full_example_file_name)
            else "size unknown"
        )
        logger.info(
            "Full-frame example readouts (angle %.2f deg; one HDU per channel: "
            "%s) "
            "written to %s (%s)",
            angle_deg,
            ", ".join(FITS_CHANNEL_NAMES.values()),
            os.path.abspath(full_example_file_name),
            size_str,
        )

    every_n_angles = _effects_full_example_every_n_angles(config)
    if (
        every_n_angles > 0
        and i_angle % every_n_angles == 0
        and run_limits["write_full_frame_example"]
    ):
        effects_full_example_file_name = (
            save_dir + format_qe_fits_effects_full_example_name(qe, angle_deg)
        )
        # ( full frames at every [tasks] effects_full_example_every_n_angles-th angle
        #   (0, N, 2N, ...), what each detector effect did: one image extension per
        #   channel and slice, named <CHANNEL>_<SLICE> (e.g. CH3DK_TRUE_READOUT, the
        #   recorded frames in ADU, then CH3DK_SHOT_NOISE, ... per effect in the
        #   order applied), each (n_dc, n_readouts, ny, nx), header EFFECT, KIND,
        #   BUNIT, EFFORDER: multiplicative = factor map, additive = change to the
        #   recorded frame (ADU); PRIMARY empty, EXT1.. listing the extensions )
        # FYI out: {int}true_readout_effects_full_example_qe_<qe>_angle_<angle>.fits;
        #          log "Wrote full-frame effect maps (true readout + ...) to ..."
        instrument_dep_terms.write_effect_maps_full_example(
            effects_full_example_file_name, header_cards=header_cards
        )

    readouts_file_name = save_dir + format_angle_qe_fits_readouts_name(
        angle_deg, qe
    )
    logger.info(
        "Writing per-source (perfect, for checking) detector readout cutouts to %s ...",
        readouts_file_name,
    )
    # ( same as above, but only the trace's bounding box plus [detector]
    #   buffer_footprint (header Y0, X0, BUFFY, BUFFX, FULLNY, FULLNX); each
    #   component (sources, instrum_systematics incl. dark) in its own noiseless
    #   frame (header PERFECT = True): for checking, NOT what a detector readout
    #   looks like; remembered as the file the extraction reads )
    # FYI out: {int}perfect_astro_sig_readout_angle_<angle>_qe_<qe>.fits;
    #          log "Wrote per-source (perfect, noiseless; for checking only) ..."
    instrument_dep_terms.write_detector_readouts(
        readouts_file_name, header_cards=header_cards, cutout=True
    )

    # the true readout of each channel: what the detector records (every source,
    # the systematics, the dark charge and the noise draws); the extraction also
    # extracts these
    # ( one cutout FITS per channel, PRIMARY (n_dc, n_readouts, ny, nx) ADU, the
    #   recorded frames, and EXPECTED (the same, noiseless); header TRUERDT = True,
    #   NOISY, NDC, DC0.., same Y0/X0 geometry as the per-source file )
    # FYI out: {int}true_readout_angle_<angle>_qe_<qe>_<CH1BR|CH2BR|CH3DK|CH4DK>.fits;
    #          {int}true_readout_effects_angle_<angle>_qe_<qe>_<channel>.fits: empty
    #          PRIMARY (EXT1.. listing the extensions), then one image extension per
    #          slice, named after it: TRUE_READOUT (ADU), then each detector effect in
    #          the order applied (e.g. SHOT_NOISE), each (n_dc, n_readouts, ny, nx),
    #          header EFFECT, KIND (additive / multiplicative), BUNIT, EFFORDER:
    #          multiplicative = factor map, additive = change to the recorded frame (ADU);
    #          log "Wrote effect maps (<channel>: true readout + ...) to ...";
    #          log "Wrote true readout (<channel>) to ...";
    #          plot only: {fyi}<YYYYMMDDHHMMSS>_true_readout_angle_<angle>_qe_<qe>.png
    #          (one panel per channel, first DC value, readout 0, log colour scale)
    instrument_dep_terms.write_true_readouts(
        angle_deg, qe, header_cards=header_cards, plot=plot
    )

    # extract counts vs. wavelength from the readouts ([extraction] method:
    # Sharp & Birchall or box sum), and put them on the wavelength solution
    logger.info("Extracting spectra from detector readouts ...")
    # ( reads the cutout FITS back and extracts, per channel and component,
    #   spectra of shape (n_dc, n_readouts, n_bins) in ADU, one slice per
    #   [detector] dark-current value, weighted with a variance image estimated
    #   from the recorded (noisy) frame; sets subsidiary_spectra_adu, and
    #   extracted_errors_adu = {"error" (reported by the extraction),
    #   "error_analytic" (the noise drawn, propagated analytically: a check),
    #   "vark" (S&B only)}; sets
    #   extracted_spectra_adu[channel] = {"per_column", "binned"}: the true
    #   readout's spectrum per detector column and rebinned into the
    #   wavelength bins;
    #   then reads the wavelength solution (first angle only; [extraction]
    #   file_name_wavel_solution_read, else file_name_wavel_solution_write)
    #   and sets extracted_spectra_wavel[channel] = {"wavel", "wavel_lo",
    #   "wavel_hi", "width", "spectra_adu", "spectra_adu_per_um", "error_adu",
    #   "error_adu_per_um"} )
    # FYI out: log "Extracted spectra (<method>) from detector readouts in ...";
    #          log per channel "measured spectrum vs its noiseless expectation:
    #          rms of (measured - expected) / analytic error = ..." (~1 if the
    #          noise draws match the analytic noise model); WARNING "Sharp &
    #          Birchall solve failed in column ..." on singular columns;
    #          log "Read wavelength solution (<n> bins, ...) from ..." (or
    #          WARNING "Wavelength solution file ... not found" -> channel
    #          bins used);
    #          plot only: {fyi}<YYYYMMDDHHMMSS>_extracted_spectra_angle_<angle>.png
    #          (first readout and DC value; three blocks of one panel per channel:
    #          SIM per-source truth (column sums of the per-source frames), SIM
    #          per-source extraction, and EXTRACTED from the true readout with its
    #          1-sigma band for S&B);
    #          plot only: {fyi}<YYYYMMDDHHMMSS>_extracted_spectra_column_vs_binned
    #          _angle_<angle>.png (one panel per channel: the true readout's
    #          spectrum per column and binned, overplotted in ADU / um)
    instrument_dep_terms.extract_spectra_from_readouts(plot=plot)

    # write condensed information at this transmission screen angle (to avoid
    # mem leak)
    # ( writes the extracted spectra for this angle: group __extracted_qe_<qe>
    #   with dc_rates, bin geometry (npix, center, width, edges), the
    #   wavelength solution used (x_start_pix, x_end_pix, wavel_per_column;
    #   attr wavel_solution_file), <channel>/<component> (n_dc, n_read,
    #   n_bins) in ADU, __error_total, __error_analytic, __vark_total, the true
    #   readout's (measured) spectrum (__extracted_adu per column,
    #   __extracted_binned_adu, __extracted_binned_error_adu and
    #   __extracted_binned_error_analytic_adu per wavelength bin), and the same in
    #   electrons under <channel>/__electrons/; attr detector_effects )
    # FYI out: {int}angle_<angle>_qe_<qe>.hdf5;
    #          log "Recorded angle ...: extracted spectra in <file>:<group>"
    record_info_at_angle_and_qe(
        angle_deg=angle_deg,
        qe=qe,
        output_channels=instrument_dep_terms.output_channels,
        save_dir=save_dir,
        t_frame=float(config["observation"]["t_int_frame"]) * u.second,
        subsidiary_spectra_adu=instrument_dep_terms.subsidiary_spectra_adu,
        extracted_spectra_adu=instrument_dep_terms.extracted_spectra_adu,
        extracted_errors_adu=instrument_dep_terms.extracted_errors_adu,
        extraction_method=instrument_dep_terms.extraction_method,
        wavel_solution=instrument_dep_terms.wavel_solution,
        detector_effect_names=[
            effect.name for effect in instrument_dep_terms.detector_effects
        ],
    )


def run_single_calculation(
    config_path: str,
    base_filename: str,
    sources_to_include: List[str],
    qe: float,
    override_stellar_mask: bool = True,
    overwrite: bool = True,
    plot: bool = False,
    system_params: Optional[dict | pd.Series] = None,
    lum_types: Optional[dict] = None,
    output_root: Optional[str] = None,
    smoke_test: bool = False,
) -> bool:
    """
    Run a single calculation with specified parameters. (Single here means single QE
    value.)

    Args:
        config_path: Path to the configuration file
        base_filename: string to distinguish individual planets (index number from df of
            planet population data)
        sources_to_include: List of sources to include in calculation
        n_int: Number of integrations
        qe: quantum efficiency
        overwrite: Whether to overwrite existing files
        plot: Whether to generate plots
        system_params: Optional[dict] = None: the planetary system parameters
        lum_types: Optional dictionary mapping the luminosities to the stellar types
        output_root: this run's output root (a run_<YYYYMMDDHHMMSS>/ tree made by
            batch_qe_nint_process / parameter_sweep); if None and simulations are
            generated, a fresh one is made under [dirs] save_s2n_data_unique_dir
            (and a copy of the log is put in it when this calculation finishes)
        smoke_test: force smoke-test mode (small, fast run; see [smoke_test] in the
            config), even if [smoke_test] enabled = False

    Returns:
        output_path: Path of the output FITS file
    """

    # write a log file even when not called via batch_run.py (no-op if one is set up)
    # ( adds a file handler to the root logger if none writes to a real file )
    # FYI out: sim_pipeline/logs/detectorsim_<timestamp>_<tag>.log (only if new);
    #          log line "Log file: ..."
    loader.ensure_logging()

    # get config things sorted out
    base_config = configparser.ConfigParser()
    base_config.read(config_path)
    # ( read True/False flags from [tasks]; nothing written )
    generate_sims = loader.config_getboolean(base_config, "tasks", "generate_sims")
    calculate_s2n = loader.config_getboolean(
        base_config, "tasks", "calculate_s2n_post_rotation"
    )
    # config-driven FYI plotting: overrides the passed-in plot flag when the key is
    # present
    plot = loader.config_getboolean(
        base_config, "tasks", "print_fyi_plots", default=plot
    )
    # ( True if --smoke was passed or [smoke_test] enabled = True; nothing written )
    smoke_test = smoke_test_enabled(base_config, force=smoke_test)

    # a fresh output tree for this run, unless the caller made one already
    made_run_root = False
    if output_root is None:
        # ( makes <save dir>/run_<YYYYMMDDHHMMSS>/ when generating simulations )
        # FYI out: log "Created new run output directory: ..."
        output_root = _new_run_root_if_generating(base_config, output_root)
        made_run_root = output_root is not None

    # Build a per-run token so parallel jobs do not clobber temp files.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_pid{os.getpid()}_{uuid.uuid4().hex[:8]}"

    # Create temporary config file with modified values: use new n_int, QE values
    # TO DO: CHECK THIS FOR CASE WHEN PLANET POPULATION IS NOT BEING DONE; DOES THE
    # ABSENCE OF A BASE_FILENAME CAUSE PROBLEMS?
    # ( copies the base config with [detector] quantum_efficiency = qe; returns the
    #   copy's path )
    # FYI out: <config dir>/parameter_sweeps/<config name>_temp_qe<qe>_<run_id>.ini
    temp_config_path_nint_qe = modify_config_file_sweep(config_path, qe, run_id=run_id)
    # ( if output_root is given, rewrites the [dirs] output root in that temp config
    #   in place; returns the same path )
    # FYI out: log line "Using overridden output root: ..." (only if output_root)
    temp_config_path_nint_qe = apply_output_root_override(
        temp_config_path_nint_qe, output_root
    )
    # smoke-test mode: shrink the run via the [smoke_test] overrides (before the
    # per-planet config, which is derived from this one)
    if smoke_test:
        # ( applies every [smoke_test] "section.key = value" to the temp config in
        #   place )
        # FYI out: WARNING log "*** SMOKE TEST MODE *** ... overrides applied to ..."
        #          listing each override
        apply_smoke_test_overrides(temp_config_path_nint_qe, force=True)
    # modify again, for a given planetary system
    if system_params is not None:
        # ( writes a further temp config with this planet's [target] parameters (Rp,
        #   Ts, Ds, Stype, PSG spectrum file, ...); returns its path; the planet's
        #   outputs go to a per-planet folder under the run root )
        # FYI out: <run root><planet/system string>_<run_id>.ini;
        #          log lines "NASA PSG spectrum file name: ..." and
        #          "Created temporary config file for one planetary system: ..."
        temp_config_path = modify_config_file_pl_system_params(
            config_path=temp_config_path_nint_qe,
            base_filename=base_filename,
            system_params=system_params,
            lum_types=lum_types,
            run_id=run_id,
        )
    else:
        temp_config_path = temp_config_path_nint_qe

    # First log entry: which config file we're using (original and temp)
    logger.info("--------------------------------")
    logger.info("Config path (base): %s", config_path)
    logger.info(
        "Config path (temporary one for this case, for batch processing): %s",
        temp_config_path,
    )

    # Load config in two forms:
    # - dict (for validation + directory creation)
    # - ConfigParser (for downstream code that expects .has_section/.options)
    # this is necessary for vestigial reasons while using only one load_config()
    # function
    # ( parses the temp config into a dict (numbers -> float, True/False -> bool) and
    #   creates every directory listed in [dirs] )
    # FYI out: log lines "[section]" / "  key = value" for the whole config, and
    #          "Created directory: ..." per [dirs] entry
    config_dict = loader.load_config(config_file=temp_config_path, makedirs=True)
    # ( checks required sections/fields and value ranges; returns True/False, does
    #   not raise except for non-numeric values )
    # FYI out: ERROR log lines e.g. "Missing telescope field: ..." for each problem
    validator.validate_config(config_dict)
    config = configparser.ConfigParser()
    config.read(temp_config_path)
    # ( builds the plot-title string (system + observation/detector parameters) and
    #   caches it in config; nothing written )
    ensure_plot_title_context(config)

    # in smoke-test mode the overridden temp config decides plotting and run size
    # ( dict: max_qe_values, max_planets, write_full_frame_example; no-op defaults
    #   when smoke mode is off; nothing written )
    run_limits = smoke_test_limits(config, force=smoke_test)
    if smoke_test:
        plot = loader.config_getboolean(
            config, "tasks", "print_fyi_plots", default=plot
        )

    # Make the overwriteable scratch FITS file unique per run.
    if config.has_section("saving") and config.has_option(
        "saving", "save_s2n_data_temp"
    ):
        temp_fits_path = config.get("saving", "save_s2n_data_temp")
        temp_root, temp_ext = os.path.splitext(temp_fits_path)
        config.set("saving", "save_s2n_data_temp", f"{temp_root}_{run_id}{temp_ext}")

    # should we simulate the observations and generate the HDF5 files?
    if generate_sims:

        logger.info("Generating simulations.")

        # never write into a tree that already holds this QE's outputs
        # ( raises FileExistsError if {int}, {counts}, {snr} or {fyi} already hold
        #   files tagged qe_<qe>; nothing written )
        assert_no_previous_outputs(config, qe)
        run_root = str(config["dirs"]["save_s2n_data_unique_dir"])
        logger.info(
            "Outputs for QE %.2f go under %s (%s)",
            qe,
            run_root,
            ", ".join(f"{d}/" for d in OUTPUT_SUBDIRS.values()),
        )

        # S/N results will be written to this file
        # Insert QE and n_int into the filename before .fits
        fname_base = temp_config_path.replace(".ini", "")
        output_fits_file_abs_path = f"{fname_base}_qe_{qe:.4f}_{run_id}.fits"

        # Useful debug info about the loaded config: list actual INI-style sections and
        # key-value pairs
        logger.info("------- Temp config contents -------")

        # log stuff from the config file
        if isinstance(config, configparser.ConfigParser):
            # Config is a ConfigParser: iterate its sections and items
            for section_name in config.sections():
                logger.info("[%s]", section_name)
                for key, value in config[section_name].items():
                    logger.info("  %s = %s", key, value)
        elif isinstance(config, dict):
            # Config is a dict-of-dicts (as returned by some loaders)
            logger.info("Top-level keys: %s", list(config.keys()))
            for section_name, section_dict in config.items():
                logger.info("[%s]", section_name)
                if isinstance(section_dict, dict):
                    for key, value in section_dict.items():
                        logger.info("  %s = %s", key, value)
                else:
                    logger.info("  (section value) %s", section_dict)
        else:
            # Fallback: just log the raw object
            logger.info("(Unrecognized config type %s; raw repr follows)", type(config))
            logger.info(repr(config))
        logger.info(
            "Running calculation with output file name = %s", output_fits_file_abs_path
        )

        # Generate sample spectral data
        logger.info("Creating sample spectral data...")
        # ( generates star BB, planet BB, exozodi and zodi spectra on a 0.1-25 um grid,
        #   writes them as text tables, and points [astrophysical_sources_library] in
        #   config at them (config modified in place) )
        # FYI out: {int}star_spectrum.txt, exoplanet_bb_spectrum.txt,
        #          exozodiacal_spectrum.txt, zodiacal_spectrum.txt;
        #          log line "Created sample data: ..." per file;
        #          plot only: {fyi}star_spectrum.png, planet_spectrum.png,
        #          exozodiacal_spectrum.png, zodiacal_spectrum_los.png,
        #          zodiacal_emission_2d.png
        create_sample_data(config, overwrite=overwrite, plot=plot)

        # instantiate astrophysical flux calculator
        logger.info("Calculating astrophysical flux...")
        # planet spectrum source is driven by systems_2_look_at, not by which
        # astrophysical sources happen to be enabled (keeps a single switch)
        systems_2_look_at = config.get(
            "system_options", "systems_2_look_at", fallback="planet_population"
        )
        if systems_2_look_at == "read_in_one_planet_spectrum":
            # ( planet spectrum read from the one model file in the library; nothing
            #   written )
            provider = SingleModelFileProvider(
                config["astrophysical_sources_library"]["exoplanet_model_10pc"]
            )
        else:
            wavelength_range = (
                float(config["wavelength_range"]["min"]),
                float(config["wavelength_range"]["max"]),
            )
            spectrum_method = config.get(
                "planet_population", "spectrum_method", fallback="blackbody"
            )
            if spectrum_method == "blackbody":
                # ( planet spectrum = blackbody from each population row's Tp, Rp;
                #   nothing written )
                generator = BlackbodyFromParamsGenerator(
                    wavelength_range=wavelength_range
                )
            elif spectrum_method == "psg":
                # ( planet spectrum from NASA PSG; nothing written here )
                generator = PSGSpectrumGenerator()
            else:
                raise ValueError(
                    f"Unknown [planet_population] spectrum_method: {spectrum_method!r}"
                )
            # ( wraps the generator so each planet gets its own spectrum )
            provider = PopulationSpectrumProvider(generator)
        # ( holds config + planet provider; computes source fluxes and the sky scene
        #   below; nothing written )
        astrophysical_sources = astrophysical.AstrophysicalSources(
            config, planet_spectrum_provider=provider
        )

        # Calculate incident flux for each source, and add on 2D positions as projected
        # on sky
        sources_astroph = {}
        for source_name in sources_to_include:
            if source_name in [
                "star",
                "star_psg",
                "exoplanet_bb",
                "exoplanet_bb_psg",
                "exoplanet_model_10pc",
                "exoplanet_psg",
                "exozodiacal",
                "exozodiacal_psg",
                "zodiacal",
            ]:
                # ( returns {"wavel", "pre_screen_astro_flux_ph_sec_m2_um"} for this
                #   source, i.e. flux incident at the telescope, ph/s/m^2/um )
                # FYI out: WARNING "Spectrum not available for ..." if unknown;
                #          plot only: {fyi}incident_<source_name>.png
                sources_astroph[source_name] = (
                    astrophysical_sources.calculate_received_astro_fluxes(
                        source_name=source_name, plot=plot, system_params=system_params
                    )
                )

        # put all the objects into the scene
        logger.info("Generating on-sky scene...")
        # ( returns {source_name: cube (n_wavel, n_pix, n_pix)}: each source placed on
        #   the sky grid ([onsky_scene] n_pix, pix_size_mas, positions); only star,
        #   exoplanet_model_10pc, exozodiacal and zodiacal have scene models )
        # FYI out: log "Constructing scene. <source> flux units are consistent: ...";
        #          WARNING "No on-sky scene model for source ..." for any other source;
        #          plot only: {fyi}scene_no_screen_fyi.png and
        #          {int}scene_no_screen.fits (PRIMARY = sum of all sources, one
        #          HDU per source named e.g. STAR, ZODIACAL, then YY_ARCSEC,
        #          XX_ARCSEC, WAVEL_UM); log "Saved on-sky scene (total + ...) to ..."
        astro_scene_perfect_no_screen = astrophysical_sources.arrange_onsky_scene(
            incident_dict=sources_astroph, plot=plot
        )

        # instantiate instrument effects, OutputChannel objects
        logger.info("Passing astrophysical flux through telescope aperture...")
        # ( holds the instrument-side state: sources_astroph, prop_dict, the four
        #   OutputChannels (with geometric wavelength bins from [detector] spec_res),
        #   detector effects (one boolean per effect in [detector_systematics_switchboard],
        #   run in signal-chain order) and instrument backgrounds
        #   ([instrument_backgrounds] enabled) )
        # FYI out: "Loaded <effect> map from ..." per file-based effect; log
        #          "Detector effects on (in signal-chain order): ...; off: ...";
        #          WARNING if no noise is drawn (shot_noise and read_noise off)
        instrument_dep_terms = InstrumentDepTerms(
            config = config,
            sources_astroph = sources_astroph,
            sources_to_include = sources_to_include,
        )

        # pristine copy of incident astrophysical source spectra, before any screen/aperture steps
        sources_astroph_pristine = copy.deepcopy(instrument_dep_terms.sources_astroph)

        # define the dispersion on the detectors (angle-independent, so done once here)
        logger.info("Defining spectral dispersion on the detectors ...")
        # ( builds the DispersionLaw (instrument_dep_terms.dispersion_law), and per
        #   channel creates the Detector and sets its wavelength-bin trace footprint
        #   ([detector] trace_start_pixel, pix_per_wavel_bin, pix_spectral_width) )
        # FYI out: {int}<[extraction] file_name_wavel_solution_write> (wavelength
        #          solution: HDUs BINS, WAVEL_COL, WAVEL_MAP; a full path in the config
        #          is used as given) and log "Wrote wavelength solution ..." (or
        #          "... not written" if the key is unset);
        #          log "Defining dispersion on detector for <channel>",
        #          "Wavelength bin <i> dispersion footprint is ... pixels";
        #          plot only, per channel: {fyi}footprint_bool_<channel>.png
        instrument_dep_terms.define_dispersion(plot=plot)

        # make 1 full rotation
        angles_deg = np.linspace(
            0, 360, num=int(config["observation"]["N_angles"]), endpoint=False
        )
        # simulate every angle (in parallel if [compute] n_cpus > 1)
        # ( runs _process_one_angle for each angle; see that function for the steps
        #   and the files each angle writes )
        _run_angles(
            _AngleRunContext(
                config=config,
                instrument_dep_terms=instrument_dep_terms,
                sources_astroph_pristine=sources_astroph_pristine,
                astro_scene_perfect_no_screen=astro_scene_perfect_no_screen,
                qe=qe,
                override_stellar_mask=override_stellar_mask,
                plot=plot,
                run_limits=run_limits,
            ),
            angles_deg,
        )

        # cubes of extracted spectra (wavelength, readout, channel), one file per (QE,
        # DC)
        logger.info("Assembling extracted-spectra cubes ...")
        # ( reads every {int}angle_*_qe_<qe>.hdf5 of this run (one at a time, sorted by
        #   angle) and stacks them; returns the written paths )
        # FYI out: {counts}extracted_cube_qe_<qe>_dc_<dc>.fits per DC value:
        #          PRIMARY measured (noisy) spectra (n_cols, n_readouts_total, 4)
        #          ADU, one HDU per component (noiseless; dark in SYSTEMATICS),
        #          EXPECTED, ERROR, ERROR_ANALYTIC, WAVELENGTH, BINS and READOUTS;
        #          log "Wrote extracted-spectra cube ..., shape ..." per file;
        #          WARNING "No angle HDF5 files for QE ..." if none found
        cube_file_names = assemble_extracted_spectra_cubes(
            read_dir=output_dir(config, INTERMEDIATE),
            qe=qe,
            save_dir=output_dir(config, COUNTS_TIME),
        )

        # cubes of photoelectron counts (wavelength, time, channel) from the BINNED
        # extracted spectra (each channel's true readout, rebinned into the
        # wavelength solution's bins), one file per (QE, DC)
        logger.info("Assembling binned photoelectron cubes ...")
        # ( reads <channel>/__electrons/__extracted_binned_adu (e-) from every
        #   {int}angle_*_qe_<qe>.hdf5 of this run, sorted by angle; time axis = one
        #   sample per readout, frames back to back )
        # out:     {counts}binned_photoelectron_cube_qe_<qe>_dc_<dc>.fits per DC value:
        #          PRIMARY (n_bins, n_times, 4) e- (measured: with the dark charge
        #          and this DC value's noise draws), ERROR, ERROR_ANALYTIC,
        #          WAVELENGTH and TIME tables; log "Wrote binned photoelectron cube
        #          ..., shape ..."
        # FYI out: plot only, first DC:
        #          {fyi}<YYYYMMDDHHMMSS>_binned_photoelectron_cube_qe_<qe>.png
        #          (one 2D panel per channel: wavelength (y) vs. time (x), log colour)
        photoelectron_cube_file_names = assemble_binned_photoelectron_cubes(
            read_dir=output_dir(config, INTERMEDIATE),
            qe=qe,
            save_dir=output_dir(config, COUNTS_TIME),
        )
        if plot and photoelectron_cube_file_names:
            plot_binned_photoelectron_cube(
                read_binned_photoelectron_cube(photoelectron_cube_file_names[0]),
                fyi_plot_path(
                    config, f"binned_photoelectron_cube_qe_{qe:04.2f}.png"
                ),
                config=config,
            )

        # 2D counts (e-) vs. wavelength and frame/time/angle, per channel and for the
        # chopped signal (a final data product, next to the cubes): FITS and PNG
        # plots always, whatever [tasks] print_fyi_plots says
        x_axis = config.get("plotting", "counts_vs_time_x_axis", fallback="frame")
        logger.info("Writing counts vs. wavelength and %s (FITS + plots) ...", x_axis)
        # ( for each cube: total counts; for the first cube also each component;
        #   5 panels each: CH1BR, CH2BR, CH3DK, CH4DK, chopped CH3DK - CH4DK;
        #   e- = ADU x gain; x axis from [plotting] counts_vs_time_x_axis =
        #   frame (default), time or angle )
        # out:     {counts}counts_vs_<x_axis>_qe_<qe>_dc_<dc>_total.fits per DC, and
        #          ..._<component>.fits per component (first DC only): one image HDU
        #          per panel (n_bins, n_readouts_total) in e-, WAVELENGTH and XEDGES
        #          tables; log "Wrote counts-vs-<x_axis> FITS (...) to ..."
        # out:     the same names with .png (always, independent of print_fyi_plots);
        #          log "Saved counts-vs-<x_axis> plot (...) to ..."
        counts_vs_time_written = counts_vs_time_products_for_cubes(
            cube_file_names, x_axis=x_axis, config=config, write_fits=True, plot=True
        )
        # the plots of the last cube (last DC value), as an example to look at
        example_pngs = [
            os.path.abspath(f) for f in counts_vs_time_written if f.endswith(".png")
        ]
        if cube_file_names and example_pngs:
            last_prefix = os.path.abspath(
                counts_vs_time_file_name(cube_file_names[-1], None, x_axis)
            ).rsplit("_total", 1)[0] + "_"
            example_pngs = [f for f in example_pngs if f.startswith(last_prefix)]
            logger.info(
                "Example counts-vs-%s plots for inspection (QE %.2f, last DC value):\n%s",
                x_axis,
                qe,
                "\n".join(f"  {f}" for f in example_pngs),
            )

        logger.info(
            "Detector outputs for QE %.2f under %s:\n"
            "  intermediate (readouts, angle HDF5, ...): %s\n"
            "    full-frame per-source example readouts: %s\n"
            "    full-frame true readout + effect maps examples: %s\n"
            "    per-source readout cutouts, for checking (one per angle): %s\n"
            "    true readout cutouts (one per angle and channel): %s\n"
            "    true readout + effect maps (one per angle and channel; one extension per effect): %s\n"
            "  counts-vs-time products (cubes, 2D plots): %s\n"
            "    extracted-spectra cubes: %s\n"
            "    binned photoelectron cubes (wavelength, time, channel): %s",
            qe,
            os.path.abspath(run_root),
            output_dir(config, INTERMEDIATE),
            (
                format_qe_fits_full_example_name(qe, angles_deg[0])
                if run_limits["write_full_frame_example"]
                else "(not written)"
            ),
            (
                f"true_readout_effects_full_example_qe_{qe:04.2f}_angle_*.fits "
                f"(every {_effects_full_example_every_n_angles(config)}th angle)"
                if run_limits["write_full_frame_example"]
                and _effects_full_example_every_n_angles(config) > 0
                else "(not written)"
            ),
            "perfect_astro_sig_readout_angle_*_qe_" + f"{qe:04.2f}.fits",
            "true_readout_angle_*_qe_" + f"{qe:04.2f}_<channel>.fits",
            "true_readout_effects_angle_*_qe_" + f"{qe:04.2f}_<channel>.fits",
            output_dir(config, COUNTS_TIME),
            ", ".join(os.path.basename(f) for f in cube_file_names) or "none",
            ", ".join(os.path.basename(f) for f in photoelectron_cube_file_names)
            or "none",
        )

    else:
        logger.info("Skipping simulation ...")

    if calculate_s2n:
        logger.info("Calculating S/N of the chopped dark outputs ...")
        # ( reads every {int}angle_*_qe_<qe>.hdf5, chops output_3_dark - output_4_dark
        #   per wavelength bin and readout, and computes, per DC value, the empirical
        #   S/N from the noisy chopped time series (the final data product; a stub
        #   returning NaN for now) and the analytic matched-filter S/N (a check);
        #   returns the S2NCube )
        # FYI out: log "SNR_tot for dc_<dc>_qe_<qe>: empirical ...; analytic check
        #          ..."; WARNING that the empirical S/N is a stub;
        #          {snr}qe_<qe>_s2n_cube.hdf5 / .pkl (snr, snr_analytic, ...);
        #          plot only: {snr}SNR_analytic_check_vs_wavelength_<dc_qe>_....png
        #          (and SNR_vs_wavelength_... once the empirical S/N has values)
        calculate_s2n_post_rotation(
            output_dir(config, INTERMEDIATE),
            config,
            save_cube_path_stem=output_dir(config, SNR),
        )
    else:
        logger.info("Not calculating S/N from HDF5 files.")

    if made_run_root:
        # the job is finished: put a copy of the log in this run's tree
        # ( copies the root logger's log file(s); the originals stay in place )
        # FYI out: <run root>detectorsim_<timestamp>_<tag>.log
        loader.copy_log_files_to(output_root)

    return True


def batch_qe_nint_process(
    base_config_path: str,
    qe_values: List[float],
    sources_to_include: List[str],
    base_filename: str = "s2n",
    overwrite: bool = True,
    plot: bool = False,
    system_params: Optional[dict | pd.Series] = None,
    lum_types: Optional[dict] = None,
    output_root: Optional[str] = None,
    smoke_test: bool = False,
) -> bool:
    """
    Run batch processing with multiple QE and n_int values.

    Args:
        base_config_path: Path to the base configuration file
        n_int_values: List of n_int values to process
        qe_values: List of qe values to process
        sources_to_include: List of sources to include in calculations
        base_filename: Base filename for output files (without extension)
        overwrite: Whether to overwrite existing files
        plot: Whether to generate plots
        system_params: Optional dictionary of the planetary system parameters
        lum_types: Optional dictionary mapping the luminosities to the stellar types
        output_root: this run's output root; if None and simulations are generated,
            one fresh run_<YYYYMMDDHHMMSS>/ tree is made here and shared by all QEs
            (and a copy of the log is put in it when the batch finishes)
        smoke_test: force smoke-test mode for every run

    Returns:
        True if run_single_calculation succeeded for every QE value
    """
    # one fresh output tree shared by every QE value of this batch
    made_run_root = False
    if output_root is None:
        base_config = configparser.ConfigParser()
        base_config.read(base_config_path)
        # ( makes <save dir>/run_<YYYYMMDDHHMMSS>/ when generating simulations )
        # FYI out: log "Created new run output directory: ..."
        output_root = _new_run_root_if_generating(base_config, output_root)
        made_run_root = output_root is not None

    # initialize for checking if all calculations for the QE, n_int run were successful
    success_all = True

    # make a manual mask over the star?
    override_stellar_mask = bool(True)
    # if override_stellar_mask:
    #     try:
    #         raw_response = input(
    #             "! ------ Inserting a manual stellar mask for ALL outputs. Proceed? (n
    # -> discard manual mask) ------- ! "
    #         )
    #     except EOFError:
    #         raw_response = "y"
    #     response = str(raw_response).strip().lower()
    #     override_stellar_mask = response in {"y", "yes", ""}
    #

    for qe in qe_values:
        # Create output filename
        logging.info("--------------------------------")
        logging.info("--------------------------------")
        logging.info("Processing single calculation:")
        logging.info("Parameter qe = %s", qe)

        # run single calculation, for range of rotation angles
        # this could involve either or both of:
        # 1. generating simulations and writing out the HDF5 files
        # 2. calculating the S/N from the HDF5 files
        time_0 = time.time()
        # ( the whole per-QE pipeline: temp configs -> spectra -> scene -> screens ->
        #   aperture -> detector -> readouts -> extraction -> cubes; returns True )
        # FYI out: everything listed in run_single_calculation (temp .ini files,
        #          readout FITS, angle HDF5, extracted-cube FITS, FYI plots)
        success = run_single_calculation(
            config_path=base_config_path,
            base_filename=base_filename,
            sources_to_include=sources_to_include,
            qe=qe,
            override_stellar_mask=override_stellar_mask,
            overwrite=overwrite,
            plot=plot,
            system_params=system_params,
            lum_types=lum_types,
            output_root=output_root,
            smoke_test=smoke_test,
        )
        time_1 = time.time()
        logging.info(
            "Time taken for run_single_calculation(): %.2f seconds", time_1 - time_0
        )

        if success:
            logging.info("  ✓ Success for the following planetary system parameters:")
            logging.info(system_params)
        else:
            logging.info("  ✗ Failed for qe=%s", qe)
        success_all = success_all and bool(
            success
        )  # was this calculation successful too?

    if made_run_root:
        # the batch is finished: put a copy of the log in this run's tree
        # FYI out: <run root>detectorsim_<timestamp>_<tag>.log
        loader.copy_log_files_to(output_root)

    return success_all


def parameter_sweep(
    config_single_obs_path: str,
    config_sweep_path: str,
    config_planet_population_path: str,
    output_root: Optional[str] = None,
    smoke_test: bool = False,
) -> None:
    """
    Run a QE/n_int parameter sweep for one system or a planet population.

    All outputs of the sweep go into one fresh run_<YYYYMMDDHHMMSS>/ tree under
    output_root (or [dirs] save_s2n_data_unique_dir), with a per-planet folder for
    planet populations; a copy of the log is put in that tree when the sweep is done.

    smoke_test forces smoke-test mode ([smoke_test] in the single-obs config): every
    run is shrunk by its overrides, and the QE values and planets are capped.
    """
    # write a log file even when not called via batch_run.py (no-op if one is set up)
    # ( adds a file handler to the root logger if none writes to a real file )
    # FYI out: sim_pipeline/logs/detectorsim_<timestamp>_<tag>.log (only if new)
    loader.ensure_logging()

    print("\nExample 3: Parameter sweep")
    print("-" * 40)

    # load in all config files once, and don't load them again
    # ( parse each config into a dict and create the directories in its [dirs] )
    # FYI out: log lines "[section]" / "  key = value" for each of the three
    #          configs, "Created directory: ..." per [dirs] entry
    config_single_obs = loader.load_config(config_file=config_single_obs_path)
    config_sweep = loader.load_config(config_file=config_sweep_path)
    config_planet_population = loader.load_config(
        config_file=config_planet_population_path
    )
    lum_types = None

    # ( smoke-test on/off, and its run-size limits; nothing written )
    smoke_test = smoke_test_enabled(config_single_obs, force=smoke_test)
    run_limits = smoke_test_limits(config_single_obs, force=smoke_test)
    if smoke_test:
        logging.warning(
            "*** SMOKE TEST MODE *** (not a science run); limits: %s", run_limits
        )

    if output_root:
        # ( absolute path with trailing separator; for the log line only )
        logging.info(
            "Top-level batch output root override: %s",
            _normalize_output_root(output_root),
        )

    # one fresh output tree for the whole sweep (so no previous run's files mix in)
    # ( makes <output root or save dir>/run_<YYYYMMDDHHMMSS>/ when generating
    #   simulations )
    # FYI out: log "Created new run output directory: ..."
    given_output_root = output_root
    output_root = _new_run_root_if_generating(config_single_obs, output_root)
    made_run_root = output_root is not None and output_root != given_output_root

    aperture_array_config_path = config_single_obs["telescope"][
        "aperture_array_config_file_name"
    ]
    with open(aperture_array_config_path, "r", encoding="utf-8") as file:
        aperture_array_definition = yaml.safe_load(file)
    n_apertures = len(aperture_array_definition["apertures"])
    logging.info("Number of apertures: %s", n_apertures)
    # which aperture pairs form the nulling and imaging baselines (checked against the
    # positions and the dark outputs' phases; ValueError on a mismatch)
    # FYI out: log "Baselines: nulling b_n = ... m, imaging b_i = ... m (b_i / b_n = ...)"
    #          (or "... no 'baselines' block ...")
    baselines = check_baselines(aperture_array_definition, aperture_array_config_path)
    if baselines:
        logging.info(
            "Baselines: nulling b_n = %.4g m, imaging b_i = %.4g m (b_i / b_n = %.4g)",
            baselines["nulling_m"],
            baselines["imaging_m"],
            baselines["ratio"],
        )
    else:
        logging.info(
            "Aperture array %s has no 'baselines' block; nulling / imaging baselines "
            "not checked",
            aperture_array_config_path,
        )

    # calculate the total collecting area of the telescope
    # ( n_apertures x pi (D/2)^2 from the aperture YAML and single_mirror_diameter;
    #   used only for the log line )
    # FYI out: log "Total collecting area of telescope: ..."
    collecting_area = compute_collecting_area_m2(config_single_obs) * u.m**2
    logging.info("Total collecting area of telescope: %s", collecting_area)

    # does the user want to look at a single planet or a planet population?
    systems_2_look_at = config_single_obs["system_options"]["systems_2_look_at"]
    if systems_2_look_at == "planet_population":
        logging.info("Applying parameter sweep to an entire planet population")
    elif systems_2_look_at == "read_in_one_planet_spectrum":
        logging.info("Applying parameter sweep to a single system")
    else:
        logging.error("Invalid system option: %s", systems_2_look_at)
        return

    # if applying a parameter sweep to every planet in a population
    if systems_2_look_at == "planet_population":
        logging.info("Applying parameter sweep to an entire planet population")

        file_name_planet_population = config_planet_population[
            "file_name_planet_population"
        ]["file_name"]
        logging.info("Reading planet population from %s", file_name_planet_population)
        lum_types = config_planet_population[
            "lum_type"
        ]  # map luminosities with stellar types
        # ( one row per planet; nothing written )
        df_planet_population = pd.read_csv(
            file_name_planet_population, skiprows=1, sep=r"\s+"
        )
        # ( left-joins the PSG *.response file names (by planet ID) onto the
        #   population; NaN where no PSG spectrum exists; nothing written )
        df_planet_population = merge_psg_spectra_to_planet_population(
            df_planet_population, config_planet_population
        )
        if run_limits["max_planets"] is not None:
            df_planet_population = df_planet_population.iloc[
                : run_limits["max_planets"]
            ]
            logging.info(
                "Smoke test: limited to the first %d planet(s)",
                len(df_planet_population),
            )

        plot = loader.config_getboolean(
            config_single_obs, "tasks", "print_fyi_plots", default=False
        )
        if plot:
            cols_to_plot = ["Rp", "Porb", "Mp", "z", "Tp", "ap"]
            fyi_plot_name = os.path.basename(
                str(
                    config_planet_population["file_name_planet_population"][
                        "fyi_plot_name"
                    ]
                )
            )
            # the population plot goes in the run's fyi_plots/ (file name from the
            # population config)
            # (file name prefixed with YYYYMMDDHHMMSS_, like all FYI plots)
            fyi_plot_path = with_timestamp_prefix(
                output_dir({"dirs": {"save_s2n_data_unique_dir": output_root}}, FYI)
                + fyi_plot_name
                if output_root
                else str(
                    config_planet_population["file_name_planet_population"][
                        "fyi_plot_name"
                    ]
                )
            )
            # ( scatter-matrix plot of the population columns above (random sample
            #   of up to 10000 planets) )
            # FYI out: {fyi}<[file_name_planet_population] fyi_plot_name>
            plot_planet_population_sample(
                df_planet_population, cols_to_plot, fyi_plot_path
            )
            logging.info("FYI plot of planet population saved to %s", fyi_plot_path)

    elif systems_2_look_at == "read_in_one_planet_spectrum":
        logging.info(
            "Applying parameter sweep to a single planetary system, with spectrum read "
            "in from file"
        )
        df_planet_population = [None]  # wrap in list for length 1

    else:
        logging.error(
            "Invalid system option (must be 'planet_population' or "
            "'read_in_one_planet_spectrum'): %s",
            systems_2_look_at,
        )
        return

    # parameter sweep
    obs = config_sweep["observation"]

    # ( [qe_start, qe_start+qe_step, ..., qe_stop] from the sweep config )
    qe_values = get_sweep_range(obs, "qe")
    if run_limits["max_qe_values"] is not None:
        qe_values = qe_values[: run_limits["max_qe_values"]]
        logging.info("Smoke test: limited to QE value(s) %s", qe_values)

    # get the astrophysical sources to include from the config file
    sources_to_include = [
        source
        for source, include in config_single_obs["astrophysical_sources_to_use"].items()
        if include in [True, "True", "true", 1, "1"]
    ]

    # loop over all the planets (note there can be multiple planets in a system)
    for pl_num in range(len(df_planet_population)):
        if isinstance(df_planet_population, pd.DataFrame):
            system_params = df_planet_population.iloc[pl_num]
            logging.info(
                "Processing system %s with parameters: %s", pl_num, system_params
            )
            base_filename = f"s2n_sweep_planet_index_{pl_num:07d}"
        else:
            system_params = None
            logging.info(
                "No planet population; doing parameter sweep for a single system"
            )
            base_filename = "s2n_sweep"

        # wraps around calculations for a single set of detector parameters
        # ( runs run_single_calculation once per QE value for this planet; returns
        #   True if all succeeded )
        # FYI out: log "Processing single calculation:", "Parameter qe = ...",
        #          "Time taken for run_single_calculation(): ...", success/failure
        #          per QE; plus all outputs of run_single_calculation
        success_all = batch_qe_nint_process(
            base_config_path=config_single_obs_path,
            qe_values=qe_values,
            sources_to_include=sources_to_include,
            base_filename=base_filename,
            overwrite=True,
            plot=True,
            system_params=system_params,
            lum_types=lum_types,
            output_root=output_root,
            smoke_test=smoke_test,
        )
        logging.info(
            "Parameter sweep completed: all calculations successful = %s", success_all
        )

    if made_run_root:
        # the sweep is finished: put a copy of the log in this run's tree
        # ( copies the root logger's log file(s); the originals stay in
        #   sim_pipeline/logs/ )
        # FYI out: <run root>detectorsim_<timestamp>_<tag>.log
        loader.copy_log_files_to(output_root)
