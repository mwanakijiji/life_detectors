"""Shared pytest fixtures (sim_pipeline/ is put on
sys.path via pyproject's pythonpath).
"""

import logging
import os

import numpy as np
import pytest
from astropy import units as u

from modules.core.instrumental.channels import OutputChannel
from modules.core.instrumental.detector import Detector
from modules.core.instrumental.dispersion import DispersionLaw
from modules.core.instrumental.wavel_solution import WavelSolution
from modules.utils.loader import LOG_DIR_ENV_VAR

CHANNEL_NAMES = ["output_1_bright", "output_2_bright", "output_3_dark", "output_4_dark"]


def pytest_addoption(parser):
    """--run-smoke opts in to the (slower) end-to-end smoke tests."""
    parser.addoption(
        "--run-smoke",
        action="store_true",
        default=False,
        help="run tests marked 'smoke' (whole-pipeline smoke-test runs)",
    )


def pytest_collection_modifyitems(config, items):
    """Skip 'smoke' tests unless --run-smoke is given."""
    if config.getoption("--run-smoke"):
        return
    skip_smoke = pytest.mark.skip(reason="smoke test: run with --run-smoke")
    for item in items:
        if "smoke" in item.keywords:
            item.add_marker(skip_smoke)


@pytest.fixture(scope="session", autouse=True)
def isolated_log_dir(tmp_path_factory):
    """Send default-location log files to a temp dir, never sim_pipeline/logs/."""
    log_dir = tmp_path_factory.mktemp("logs")
    previous = os.environ.get(LOG_DIR_ENV_VAR)
    os.environ[LOG_DIR_ENV_VAR] = str(log_dir)
    yield log_dir
    if previous is None:
        os.environ.pop(LOG_DIR_ENV_VAR, None)
    else:
        os.environ[LOG_DIR_ENV_VAR] = previous
    # close file handlers that ensure_logging() attached during the session
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, logging.FileHandler) and str(
            handler.baseFilename
        ).startswith(str(log_dir)):
            root.removeHandler(handler)
            handler.close()


# first detector column of the fake per-column extraction (make_output_channels /
# make_column_solution)
TEST_FIRST_COLUMN = 10
TEST_NPIX_EFF = 3.0


@pytest.fixture
def make_column_solution():
    """
    Factory for a WavelSolution whose per-column wavelengths (WAVEL_COL) cover
    n_cols detector columns from TEST_FIRST_COLUMN (geometric, 5-6 um), with two
    wavelength bins spanning them (bins kept only for bookkeeping).
    """

    def _make(n_cols: int = 3, n_pix_x: int = 400):
        wavel_col = np.full(n_pix_x, np.nan)
        wavel_col[TEST_FIRST_COLUMN : TEST_FIRST_COLUMN + n_cols] = np.geomspace(
            5.0, 6.0, n_cols
        )
        x0 = float(TEST_FIRST_COLUMN)
        return WavelSolution.from_bin_edges(
            np.array([4.9, 5.5, 6.1]) * u.um,
            source="test solution",
            x_edges=np.array([x0, x0 + n_cols / 2, x0 + n_cols]),
            wavel_col=wavel_col * u.um,
        )

    return _make


@pytest.fixture
def make_extraction_kwargs():
    """
    Factory for the per-column extraction's keyword arguments of
    readouts.extract_spectra_from_readouts: the wavelength solution of the config's
    dispersion law (bins geometric over 5-6.5 um, per-column wavelengths), and the
    Gaussian profile / box parameters. Defaults suit the 3-row trace from y = 100
    (centre 101.5); sigma 0.3 keeps the profile's tails beyond the trace rows ~3e-7,
    so a tight cutout (only the trace rows) and the full frame give the same result.
    """

    def _make(
        config,
        n_bins: int = 3,
        center_y: float = 101.5,
        sigma_y: float = 0.3,
        box_half_height: float = 1.5,
    ):
        law = DispersionLaw(config)
        edges = np.geomspace(5.0, 6.5, n_bins + 1) * u.um
        n_pix_x = Detector(config=config, num_wavel_bins=n_bins).n_pix_x
        wavel_col = law.wavel_at_x(np.arange(n_pix_x) + 0.5, edges) * u.um
        x_edges = law.starting_pixel[1] + law.pix_per_wavel_bin * np.arange(n_bins + 1)
        solution = WavelSolution.from_bin_edges(
            edges, source="test", x_edges=x_edges, wavel_col=wavel_col
        )
        return {
            "wavel_solution": solution,
            "profile_center_y": center_y,
            "profile_sigma_y": sigma_y,
            "box_half_height": box_half_height,
        }

    return _make


@pytest.fixture
def make_output_channels():
    """
    Factory for the four OutputChannels with real detectors and footprints. Each
    channel also has extracted_x_col_pix / extracted_npix_eff for n_bins columns
    from TEST_FIRST_COLUMN (as after a per-column extraction; matches
    make_column_solution(n_cols=n_bins)).
    """

    def _make(n_bins: int = 3, gain: float = 2.0):
        config = {
            "detector": {
                "size": "400",
                "pitch_pix": "25",
                "pix_per_wavel_bin": "2.2",
                "pix_spectral_width": "3",
                "quantum_efficiency": "0.8",
                "gain": str(gain),
            }
        }
        edges = np.linspace(5.0, 5.0 + 0.5 * n_bins, n_bins + 1) * u.um
        channels = {}
        for name in CHANNEL_NAMES:
            det = Detector(config=config, num_wavel_bins=n_bins)
            law = DispersionLaw(config)
            det.set_footprint(law.make_footprint(det.n_pix_y, det.n_pix_x, n_bins))
            channels[name] = OutputChannel(
                name=name,
                detector=det,
                bin_edges=edges,
                bin_centers=0.5 * (edges[:-1] + edges[1:]),
                bin_widths=np.diff(edges),
                extracted_x_col_pix=TEST_FIRST_COLUMN + np.arange(n_bins) + 0.5,
                extracted_npix_eff=np.full(n_bins, TEST_NPIX_EFF),
            )
        return channels

    return _make
