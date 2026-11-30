"""Tests for the counts vs. wavelength and time plots built from extracted cubes."""

# pytest fixtures are injected by argument name
# pylint: disable=redefined-outer-name,protected-access

import logging
import os

import matplotlib

matplotlib.use("Agg")

# pylint: disable=wrong-import-position
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from astropy import units as u  # noqa: E402
from astropy.io import fits  # noqa: E402

from modules.core.calculator.extracted_cube import (  # noqa: E402
    assemble_extracted_spectra_cubes,
    read_extracted_cube,
)
from modules.utils.helpers.hdf5_io import record_info_at_angle_and_qe  # noqa: E402
from modules.viz import time_series  # noqa: E402

NAMES = ["output_1_bright", "output_2_bright", "output_3_dark", "output_4_dark"]
N_BINS, N_READ, ANGLES = 3, 2, (0.0, 120.0, 240.0)
GAIN = 2.0


@pytest.fixture
def cube_files(tmp_path, make_output_channels, make_column_solution):
    """Three angles x two readouts; star counts depend on channel and angle."""
    channels = make_output_channels(n_bins=N_BINS, gain=GAIN)
    solution = make_column_solution(N_BINS)
    for channel in channels.values():
        channel.detector.dark_current_rate_e_pix_sec = (
            np.array([0.0, 0.5]) * u.electron / (u.pix * u.s)
        )
    for i_angle, angle in enumerate(ANGLES):
        extracted = {
            name: {
                "star": np.full((2, N_READ, N_BINS), 10.0 * (i_ch + 1) + i_angle)
                * u.adu,
                "instrum_systematics": np.zeros((2, N_READ, N_BINS)) * u.adu,
                # the dark charge, extracted from its own frame (grows with DC)
                "dark_current": np.stack(
                    [np.full((N_READ, N_BINS), 5.0 * dc) for dc in (0.0, 0.5)]
                )
                * u.adu,
            }
            for i_ch, name in enumerate(NAMES)
        }
        record_info_at_angle_and_qe(
            angle_deg=angle,
            qe=0.7,
            output_channels=channels,
            save_dir=str(tmp_path) + "/",
            t_frame=10.0 * u.s,
            subsidiary_spectra_adu=extracted,
            wavel_solution=solution,
        )
    return assemble_extracted_spectra_cubes(
        read_dir=str(tmp_path) + "/", qe=0.7, save_dir=str(tmp_path) + "/"
    )


def test_read_extracted_cube(cube_files):
    assert len(cube_files) == 2  # one per DC value
    cube = read_extracted_cube(cube_files[0])
    n_total = len(ANGLES) * N_READ
    assert cube["total_adu"].shape == (N_BINS, n_total, 4)
    assert cube["channels"] == ["CH1BR", "CH2BR", "CH3DK", "CH4DK"]
    assert set(cube["components_adu"]) == {
        "star",
        "instrum_systematics",
        "dark_current",
    }
    assert cube["gain"] == GAIN
    assert cube["t_frame_s"] == 10.0
    assert cube["n_angles"] == 3 and cube["n_readouts_per_angle"] == N_READ
    np.testing.assert_allclose(cube["angle_deg"], np.repeat(ANGLES, N_READ))
    np.testing.assert_allclose(cube["wavel_hi"][:-1], cube["wavel_lo"][1:])
    # per-column axis, plus the solution's bins for resampling
    assert cube["x_col_pix"].shape == (N_BINS,)
    np.testing.assert_allclose(cube["bins"]["wavel_lo"], [4.9, 5.5])
    # star in channel 3 at angle index 1 (first readout of that angle) = 10 * 3 + 1
    np.testing.assert_allclose(cube["components_adu"]["star"][:, N_READ, 2], 31.0)


@pytest.mark.parametrize(
    ("x_axis", "first", "last"),
    [
        ("frame", -0.5, 5.5),
        ("time", 0.0, 60.0),  # 6 frames x 10 s
        ("angle", 0.0, 360.0),  # 3 angles x 120 deg, 2 readouts each
    ],
)
def test_x_edges(cube_files, x_axis, first, last):
    cube = read_extracted_cube(cube_files[0])
    edges, label = time_series._x_edges_and_label(cube, x_axis)
    assert edges.size == len(ANGLES) * N_READ + 1
    assert edges[0] == pytest.approx(first)
    assert edges[-1] == pytest.approx(last)
    assert np.all(np.diff(edges) > 0)
    assert label


def test_x_edges_rejects_unknown_axis(cube_files):
    with pytest.raises(ValueError, match="x_axis"):
        time_series._x_edges_and_label(read_extracted_cube(cube_files[0]), "nope")


def test_color_limits_symmetric_and_constant():
    lo, hi = time_series._color_limits(np.array([-1.0, 0.0, 3.0]), symmetric=True)
    assert lo == -hi and hi > 0
    lo, hi = time_series._color_limits(np.zeros(5), symmetric=False)
    assert hi > lo


def test_file_name():
    name = time_series.counts_vs_time_file_name(
        "/out/extracted_cube_qe_0.70_dc_00.500.fits", "star", "angle"
    )
    assert name == "/out/counts_vs_angle_qe_0.70_dc_00.500_star.png"
    assert time_series.counts_vs_time_file_name(
        "/out/extracted_cube_qe_0.70_dc_00.500.fits", None, "frame"
    ).endswith("_total.png")


@pytest.mark.parametrize("x_axis", ["frame", "time", "angle"])
def test_plot_writes_png(cube_files, tmp_path, x_axis):
    cube = read_extracted_cube(cube_files[0])
    out = tmp_path / f"counts_{x_axis}.png"
    time_series.plot_counts_vs_time(cube, str(out), component="star", x_axis=x_axis)
    assert out.exists() and out.stat().st_size > 0


def test_plot_for_cubes_writes_total_per_dc_and_components_once(cube_files):
    written = time_series.plot_counts_vs_time_for_cubes(cube_files, x_axis="frame")
    # first DC: total + 3 components; second DC: total only
    assert len(written) == 1 + 3 + 1
    for path in written:
        assert os.path.exists(path)
    assert sum(p.endswith("_total.png") for p in written) == 2


def test_fits_matches_plot_panels(cube_files, tmp_path):
    # pylint: disable-next=import-outside-toplevel
    from astropy.io import fits

    cube = read_extracted_cube(cube_files[0])
    out = tmp_path / "counts.fits"
    time_series.write_counts_vs_time_fits(cube, str(out), component="star")
    with fits.open(out) as hdul:
        names = [hdu.name for hdu in hdul]
        assert names[1:] == list(cube["channels"]) + [
            "CHOPPED",
            "WAVELENGTH",
            "XEDGES",
        ]
        star_e = cube["components_adu"]["star"] * GAIN
        np.testing.assert_allclose(hdul["CH3DK"].data, star_e[:, :, 2])
        np.testing.assert_allclose(
            hdul["CHOPPED"].data, star_e[:, :, 2] - star_e[:, :, 3]
        )
        assert hdul["XEDGES"].data["edge"].size == cube["angle_deg"].size + 1
        assert hdul[0].header["COMPONT"] == "star"


def test_products_without_plot_write_fits_only(cube_files):
    written = time_series.counts_vs_time_products_for_cubes(
        cube_files, x_axis="angle", plot=False
    )
    assert len(written) == 1 + 3 + 1
    assert all(p.endswith(".fits") and os.path.exists(p) for p in written)


def test_run_id_and_log_file_carried_from_cube_to_counts_vs_time(
    tmp_path, make_output_channels, make_column_solution
):
    # a cube made inside a run directory, while logging to a file
    run_dir = tmp_path / "save" / "run_20261127112954"
    out_dir = run_dir / "products_counts_vs_time"
    out_dir.mkdir(parents=True)
    channels = make_output_channels(n_bins=N_BINS, gain=GAIN)
    for channel in channels.values():
        channel.detector.dark_current_rate_e_pix_sec = (
            np.array([0.0]) * u.electron / (u.pix * u.s)
        )
    record_info_at_angle_and_qe(
        angle_deg=0.0,
        qe=0.7,
        output_channels=channels,
        save_dir=str(out_dir) + "/",
        t_frame=10.0 * u.s,
        subsidiary_spectra_adu={
            name: {"star": np.ones((1, N_READ, N_BINS)) * u.adu} for name in NAMES
        },
        wavel_solution=make_column_solution(N_BINS),
    )
    log_path = tmp_path / "detectorsim_20261127_112954_pid1_abcd.log"
    handler = logging.FileHandler(log_path)
    logging.getLogger().addHandler(handler)
    try:
        cube_files = assemble_extracted_spectra_cubes(
            read_dir=str(out_dir) + "/", qe=0.7, save_dir=str(out_dir) + "/"
        )
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()

    cube = read_extracted_cube(cube_files[0])
    assert cube["run_id"] == "run_20261127112954"
    assert log_path.name in cube["log_files"]

    out = str(tmp_path / "cvt.fits")
    time_series.write_counts_vs_time_fits(cube, out)
    with fits.open(out) as hdul:
        header = hdul[0].header
        assert header["RUNID"] == "run_20261127112954"
        log_names = [v for k, v in header.items() if k.startswith("LOGFILE")]
        assert log_path.name in log_names
    assert time_series._provenance_line(cube).startswith("run: run_20261127112954; log:")
