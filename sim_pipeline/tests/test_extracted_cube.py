"""Tests for assembling extracted spectra into (wavelength = detector column, readout,
channel) cubes."""

import numpy as np
from astropy import units as u
from astropy.io import fits

from modules.core.calculator.extracted_cube import (
    assemble_binned_photoelectron_cubes,
    assemble_extracted_spectra_cubes,
    read_binned_photoelectron_cube,
)
from modules.utils.helpers.hdf5_io import record_info_at_angle_and_qe
from modules.viz.time_series import plot_binned_photoelectron_cube

CHANNELS = ["output_1_bright", "output_2_bright", "output_3_dark", "output_4_dark"]
N_BINS, N_READ = 3, 2
T_FRAME, GAIN = 10.0, 2.0
DC_RATES = [0.1, 0.2]


def _star_value(angle_deg, readout, channel_index, wavel_bin, i_dc=0):
    # distinct value for every (DC, angle, readout, channel, bin)
    return (
        10000 * i_dc + 1000 * angle_deg + 100 * readout + 10 * channel_index + wavel_bin
    )


def _error_value(angle_deg, readout, channel_index, wavel_bin, i_dc):
    return 0.5 * _star_value(angle_deg, readout, channel_index, wavel_bin, i_dc) + 1.0


def _per_dc(fn, angle, i_ch):
    return np.array(
        [
            [
                [fn(angle, r, i_ch, b, i_dc) for b in range(N_BINS)]
                for r in range(N_READ)
            ]
            for i_dc in range(len(DC_RATES))
        ],
        dtype=float,
    )


def _dark_value(i_dc):
    # the dark charge (part of the instrum_systematics component): grows with DC
    return 3.0 * DC_RATES[i_dc]


def _measured_value(angle_deg, readout, channel_index, wavel_bin, i_dc):
    # the measured (noisy) spectrum: the expectation plus a "noise" offset
    return (
        _star_value(angle_deg, readout, channel_index, wavel_bin, i_dc)
        + 0.5
        + _dark_value(i_dc)
        + 0.01 * (wavel_bin + 1)
    )


def _write_angle_files(
    save_dir,
    output_channels,
    angles,
    solution,
    qe=0.8,
    with_errors=True,
    with_measured=False,
):
    for channel in output_channels.values():
        channel.detector.dark_current_rate_e_pix_sec = (
            np.array(DC_RATES) * u.electron / (u.pix * u.s)
        )
    n_dc = len(DC_RATES)
    # instrum_systematics: a 0.5 ADU pedestal plus the dark charge
    systematics = np.stack(
        [np.full((N_READ, N_BINS), 0.5 + _dark_value(i)) for i in range(n_dc)]
    )
    for angle in angles:
        extracted = {
            name: {
                "star": _per_dc(_star_value, angle, i_ch) * u.adu,
                "instrum_systematics": systematics * u.adu,
            }
            for i_ch, name in enumerate(CHANNELS)
        }
        errors = {
            name: {
                "error": _per_dc(_error_value, angle, i_ch) * u.adu,
                "error_analytic": 2.0 * _per_dc(_error_value, angle, i_ch) * u.adu,
                "vark": np.ones((n_dc, N_READ, N_BINS)) * u.adu**2,
            }
            for i_ch, name in enumerate(CHANNELS)
        }
        measured = None
        if with_measured:
            measured = {
                name: {
                    "per_column": {"adu": _per_dc(_measured_value, angle, i_ch) * u.adu},
                    "binned": {"adu": np.ones((n_dc, N_READ, 2)) * u.adu},
                }
                for i_ch, name in enumerate(CHANNELS)
            }
        record_info_at_angle_and_qe(
            angle_deg=angle,
            qe=qe,
            output_channels=output_channels,
            save_dir=save_dir,
            t_frame=T_FRAME * u.s,
            subsidiary_spectra_adu=extracted,
            extracted_errors_adu=errors if with_errors else None,
            extraction_method="sharp_birchall" if with_errors else "box_sum",
            wavel_solution=solution,
            extracted_spectra_adu=measured,
            detector_effect_names=["additive_stateless_dark_current", "shot_noise"],
        )


def test_assembles_one_cube_per_dc_with_readouts_ordered_by_angle(
    tmp_path, make_output_channels, make_column_solution
):
    save_dir = str(tmp_path) + "/"
    output_channels = make_output_channels(n_bins=N_BINS, gain=GAIN)
    solution = make_column_solution(N_BINS)
    ref = output_channels["output_3_dark"]
    npix = ref.extracted_npix_eff
    angles = [240.0, 0.0, 120.0]  # written out of order on purpose
    _write_angle_files(save_dir, output_channels, angles, solution)
    # a different-QE file must be ignored
    _write_angle_files(save_dir, output_channels, [0.0], solution, qe=0.5)

    written = assemble_extracted_spectra_cubes(
        read_dir=save_dir, qe=0.8, save_dir=save_dir
    )

    assert [p.rsplit("/", 1)[-1] for p in written] == [
        "extracted_cube_qe_0.80_dc_00.100.fits",
        "extracted_cube_qe_0.80_dc_00.200.fits",
    ]
    sorted_angles = sorted(angles)
    for i_dc, (file_name, dc) in enumerate(zip(written, DC_RATES)):
        with fits.open(file_name) as hdul:
            total = hdul[0].data
            assert total.shape == (N_BINS, len(angles) * N_READ, len(CHANNELS))
            assert hdul[0].header["DC"] == dc
            assert hdul[0].header["QE"] == 0.8
            assert hdul[0].header["EXTRACT"] == "sharp_birchall"
            assert [hdul[0].header[f"CHAN{i}"] for i in range(4)] == [
                "CH1BR",
                "CH2BR",
                "CH3DK",
                "CH4DK",
            ]

            star = hdul["STAR"].data
            for i_angle, angle in enumerate(sorted_angles):
                for r in range(N_READ):
                    col = i_angle * N_READ + r
                    for i_ch in range(len(CHANNELS)):
                        expected = [
                            _star_value(angle, r, i_ch, b, i_dc) for b in range(N_BINS)
                        ]
                        assert np.allclose(star[:, col, i_ch], expected)
                        expected_error = [
                            _error_value(angle, r, i_ch, b, i_dc) for b in range(N_BINS)
                        ]
                        assert np.allclose(
                            hdul["ERROR"].data[:, col, i_ch], expected_error
                        )

            # the dark charge is in the systematics (no separate component)
            assert "DARK_CURRENT" not in hdul
            systematics = hdul["INSTRUM_SYSTEMATICS"].data
            assert np.allclose(systematics, 0.5 + _dark_value(i_dc))
            expected = star + systematics
            assert np.allclose(hdul["EXPECTED"].data, expected)
            # no measured spectrum in these files: PRIMARY falls back to EXPECTED
            assert hdul[0].header["MEASURED"] is False
            assert np.allclose(total, expected)
            assert np.allclose(hdul["ERROR_ANALYTIC"].data, 2.0 * hdul["ERROR"].data)
            assert hdul[0].header["DETEFFS"] == (
                "additive_stateless_dark_current, shot_noise"
            )

            readouts = hdul["READOUTS"].data
            assert np.allclose(readouts["angle_deg"], np.repeat(sorted_angles, N_READ))
            assert list(readouts["readout_index"]) == [0, 1] * len(angles)
            # wavelength axis: one row per extracted detector column
            wavelength = hdul["WAVELENGTH"].data
            assert np.allclose(wavelength["x_col_pix"], ref.extracted_x_col_pix)
            assert np.allclose(wavelength["center"], np.geomspace(5.0, 6.0, N_BINS))
            assert np.allclose(wavelength["upper_edge"][:-1], wavelength["lower_edge"][1:])
            assert np.allclose(wavelength["npix"], npix)
            # the wavelength solution's bins are carried along for resampling
            bins = hdul["BINS"].data
            assert np.allclose(bins["wavel_lo"], solution.wavel_lo.value)
            assert np.allclose(bins["wavel_hi"], solution.wavel_hi.value)
            assert np.allclose(bins["x_start_pix"], solution.x_lo.value)
            assert np.allclose(bins["x_end_pix"], solution.x_hi.value)


def test_no_error_hdu_without_errors(
    tmp_path, make_output_channels, make_column_solution
):
    save_dir = str(tmp_path) + "/"
    output_channels = make_output_channels(n_bins=N_BINS, gain=GAIN)
    _write_angle_files(
        save_dir,
        output_channels,
        [0.0],
        make_column_solution(N_BINS),
        with_errors=False,
    )
    written = assemble_extracted_spectra_cubes(
        read_dir=save_dir, qe=0.8, save_dir=save_dir
    )
    with fits.open(written[0]) as hdul:
        assert "ERROR" not in [h.name for h in hdul]
        assert hdul[0].header["EXTRACT"] == "box_sum"
        # component list excludes the __ datasets
        assert {h.name for h in hdul[1:-3]} == {
            "STAR",
            "INSTRUM_SYSTEMATICS",
            "EXPECTED",
        }


def test_primary_is_the_measured_spectrum(
    tmp_path, make_output_channels, make_column_solution
):
    save_dir = str(tmp_path) + "/"
    output_channels = make_output_channels(n_bins=N_BINS, gain=GAIN)
    _write_angle_files(
        save_dir,
        output_channels,
        [0.0, 120.0],
        make_column_solution(N_BINS),
        with_measured=True,
    )
    written = assemble_extracted_spectra_cubes(
        read_dir=save_dir, qe=0.8, save_dir=save_dir
    )
    for i_dc, file_name in enumerate(written):
        with fits.open(file_name) as hdul:
            assert hdul[0].header["MEASURED"] is True
            for i_angle, angle in enumerate([0.0, 120.0]):
                for r in range(N_READ):
                    col = i_angle * N_READ + r
                    for i_ch in range(len(CHANNELS)):
                        expected = [
                            _measured_value(angle, r, i_ch, b, i_dc)
                            for b in range(N_BINS)
                        ]
                        assert np.allclose(hdul[0].data[:, col, i_ch], expected)
            # measured - expected: the "noise"
            residual = hdul[0].data - hdul["EXPECTED"].data
            assert np.allclose(residual, 0.01 * (np.arange(N_BINS) + 1)[:, None, None])


def test_no_angle_files_writes_nothing(tmp_path):
    written = assemble_extracted_spectra_cubes(
        read_dir=str(tmp_path) + "/", qe=0.8, save_dir=str(tmp_path) + "/"
    )
    assert isinstance(written, list) and not written
    assert not list(tmp_path.iterdir())


# --- binned photoelectron cubes (wavelength, time, channel) ---

N_WAVEL_BINS = 2  # bins of the wavelength solution (distinct from the N_BINS columns)


def _binned_value(angle_deg, readout, channel_index, wavel_bin):
    return 1000 * angle_deg + 100 * readout + 10 * channel_index + wavel_bin + 1.0


def _write_binned_angle_files(save_dir, output_channels, angles, solution, qe=0.8):
    for channel in output_channels.values():
        channel.detector.dark_current_rate_e_pix_sec = (
            np.array(DC_RATES) * u.electron / (u.pix * u.s)
        )
    n_dc = len(DC_RATES)
    for angle in angles:
        subsidiary = {
            name: {"star": np.ones((n_dc, N_READ, N_BINS)) * u.adu}
            for name in CHANNELS
        }
        extracted = {}
        for i_ch, name in enumerate(CHANNELS):
            binned_adu = np.array(
                [
                    [
                        [_binned_value(angle, r, i_ch, b) for b in range(N_WAVEL_BINS)]
                        for r in range(N_READ)
                    ]
                ]
                * n_dc
            )
            # error grows with DC; the counts do not
            binned_error = np.stack(
                [0.1 * (i_dc + 1) * binned_adu[i_dc] for i_dc in range(n_dc)]
            )
            extracted[name] = {
                "per_column": {"adu": np.ones((n_dc, N_READ, N_BINS)) * u.adu},
                "binned": {
                    "adu": binned_adu * u.adu,
                    "error_adu": binned_error * u.adu,
                },
            }
        record_info_at_angle_and_qe(
            angle_deg=angle,
            qe=qe,
            output_channels=output_channels,
            save_dir=save_dir,
            t_frame=T_FRAME * u.s,
            subsidiary_spectra_adu=subsidiary,
            wavel_solution=solution,
            extracted_spectra_adu=extracted,
        )


def test_binned_photoelectron_cube_is_wavelength_time_channel_in_electrons(
    tmp_path, make_output_channels, make_column_solution
):
    save_dir = str(tmp_path) + "/"
    output_channels = make_output_channels(n_bins=N_BINS, gain=GAIN)
    solution = make_column_solution(N_BINS)
    angles = [240.0, 0.0, 120.0]  # written out of order on purpose
    _write_binned_angle_files(save_dir, output_channels, angles, solution)
    _write_binned_angle_files(save_dir, output_channels, [0.0], solution, qe=0.5)

    written = assemble_binned_photoelectron_cubes(
        read_dir=save_dir, qe=0.8, save_dir=save_dir
    )

    assert [p.rsplit("/", 1)[-1] for p in written] == [
        "binned_photoelectron_cube_qe_0.80_dc_00.100.fits",
        "binned_photoelectron_cube_qe_0.80_dc_00.200.fits",
    ]
    sorted_angles = sorted(angles)
    n_times = len(angles) * N_READ
    for i_dc, file_name in enumerate(written):
        cube = read_binned_photoelectron_cube(file_name)
        assert cube["counts_e"].shape == (N_WAVEL_BINS, n_times, len(CHANNELS))
        assert cube["channels"] == ["CH1BR", "CH2BR", "CH3DK", "CH4DK"]
        assert cube["dc"] == DC_RATES[i_dc]
        for i_angle, angle in enumerate(sorted_angles):
            for r in range(N_READ):
                t = i_angle * N_READ + r
                for i_ch in range(len(CHANNELS)):
                    expected_e = GAIN * np.array(
                        [_binned_value(angle, r, i_ch, b) for b in range(N_WAVEL_BINS)]
                    )
                    np.testing.assert_allclose(cube["counts_e"][:, t, i_ch], expected_e)
                    np.testing.assert_allclose(
                        cube["error_e"][:, t, i_ch], 0.1 * (i_dc + 1) * expected_e
                    )
        # time axis: frames back to back, angles sorted
        np.testing.assert_allclose(cube["time_start_s"], np.arange(n_times) * T_FRAME)
        np.testing.assert_allclose(cube["time_mid_s"], cube["time_start_s"] + T_FRAME / 2)
        np.testing.assert_allclose(cube["angle_deg"], np.repeat(sorted_angles, N_READ))
        # wavelength axis: the solution's bins
        np.testing.assert_allclose(cube["wavel_lo"], solution.wavel_lo.value)
        np.testing.assert_allclose(cube["wavel_cen"], solution.wavel_cen.value)
        np.testing.assert_allclose(cube["wavel_hi"], solution.wavel_hi.value)
        with fits.open(file_name) as hdul:
            assert hdul[0].header["BUNIT"] == "electron"
            assert hdul["ERROR"].header["BUNIT"] == "electron"

    # the counts do not depend on DC
    np.testing.assert_array_equal(
        read_binned_photoelectron_cube(written[0])["counts_e"],
        read_binned_photoelectron_cube(written[1])["counts_e"],
    )

    out = tmp_path / "photoelectron_cube.png"
    plot_binned_photoelectron_cube(read_binned_photoelectron_cube(written[0]), str(out))
    assert out.exists() and out.stat().st_size > 0


def test_binned_photoelectron_cube_no_angle_files_writes_nothing(tmp_path):
    written = assemble_binned_photoelectron_cubes(
        read_dir=str(tmp_path) + "/", qe=0.8, save_dir=str(tmp_path) + "/"
    )
    assert isinstance(written, list) and not written
