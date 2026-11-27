"""Tests for reading the wavelength solution and applying it to extracted spectra."""

# pytest fixtures are injected by argument name
# pylint: disable=redefined-outer-name

import matplotlib

matplotlib.use("Agg")

# pylint: disable=wrong-import-position
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from astropy import units as u  # noqa: E402

from modules.core.instrumental.dispersion import (  # noqa: E402
    DispersionLaw,
    wavel_bin_edges_from_config,
)
from modules.core.instrumental.pipeline import InstrumentDepTerms  # noqa: E402
from modules.core.instrumental.wavel_solution import (  # noqa: E402
    WavelSolution,
    apply_wavel_solution,
    read_wavel_solution,
    rebin_columns_to_wavel_bins,
    wavel_at_x,
    wavel_solution_file_from_config,
)
from modules.viz.extraction import plot_extracted_spectra  # noqa: E402


@pytest.fixture
def config(tmp_path):
    """400x400 detector, trace from (100, 300), R = 20 over 4-18 um (30 bins)."""
    return {
        "detector": {
            "size": "400",
            "pitch_pix": "25",
            "pix_per_wavel_bin": "2.2",
            "pix_spectral_width": "3",
            "quantum_efficiency": "0.8",
            "spec_res": "20",
            "trace_start_pixel": "100, 300",
            "gain": "2.0",
            "read_noise": "6.0",
            "dark_current": "0.1",
        },
        "wavelength_range": {"min": "4.0", "max": "18.0"},
        "observation": {"t_int_frame": "10", "N_int_per_angle": "2"},
        "extraction": {
            "method": "box_sum",
            "file_name_wavel_solution_write": str(tmp_path / "wavel_solution.fits"),
        },
        "dirs": {"save_s2n_data_unique_dir": str(tmp_path) + "/"},
    }


def _fake_spectra(n_cols, n_dc=1, n_read=2):
    return {
        "output_3_dark": {
            "star": np.ones((n_dc, n_read, n_cols)) * u.adu,
            "instrum_systematics": np.zeros((n_dc, n_read, n_cols)) * u.adu,
        }
    }


def _column_solution(config):
    """The dispersion law's solution (bins + per-column wavelengths), and the centres
    of the columns it gives a wavelength (the trace: x = 300 .. 366)."""
    edges = wavel_bin_edges_from_config(config)
    law = DispersionLaw(config)
    wavel_col = law.wavel_at_x(np.arange(400) + 0.5, edges) * u.um
    x_edges = law.starting_pixel[1] + law.pix_per_wavel_bin * np.arange(edges.size)
    solution = WavelSolution.from_bin_edges(
        edges, source="test", x_edges=x_edges, wavel_col=wavel_col
    )
    x_col = np.flatnonzero(np.isfinite(wavel_col.value)) + 0.5
    return solution, x_col


def test_read_matches_written_solution(config, tmp_path):
    out = str(tmp_path / "w.fits")
    DispersionLaw(config).write_wavel_solution(config, file_name=out)
    solution = read_wavel_solution(out)
    edges = wavel_bin_edges_from_config(config)
    assert solution.n_bins == edges.size - 1
    assert u.allclose(solution.wavel_lo, edges[:-1])
    assert u.allclose(solution.wavel_hi, edges[1:])
    assert u.allclose(solution.wavel_cen, np.sqrt(edges[:-1] * edges[1:]))
    assert u.allclose(solution.width, edges[1:] - edges[:-1])
    assert solution.source == out


def test_file_from_config_prefers_read_key(config):
    assert wavel_solution_file_from_config(config).endswith("wavel_solution.fits")
    config["extraction"]["file_name_wavel_solution_read"] = "/other/solution.fits"
    assert wavel_solution_file_from_config(config) == "/other/solution.fits"
    assert wavel_solution_file_from_config({"extraction": {}}) is None
    assert wavel_solution_file_from_config({}) is None


def test_apply_attaches_wavelength_and_per_um(config):
    solution, x_col = _column_solution(config)
    spectra = _fake_spectra(x_col.size)
    errors = {"output_3_dark": {"error": np.full((1, 2, x_col.size), 0.5) * u.adu}}
    out = apply_wavel_solution(
        spectra, solution, errors, x_col_pix={"output_3_dark": x_col}
    )

    entry = out["output_3_dark"]
    # each column's wavelength: the solution's per-column value at its centre
    assert u.allclose(entry["wavel"], solution.wavel_col[x_col.astype(int)])
    assert np.all(entry["wavel_lo"] < entry["wavel"])
    assert np.all(entry["wavel"] < entry["wavel_hi"])
    assert u.allclose(entry["wavel_hi"][:-1], entry["wavel_lo"][1:])
    assert u.allclose(entry["width"], entry["wavel_hi"] - entry["wavel_lo"])
    np.testing.assert_allclose(entry["x_col_pix"], x_col)
    assert entry["spectra_adu"] is spectra["output_3_dark"]
    per_um = entry["spectra_adu_per_um"]["star"]
    assert per_um.unit == u.adu / u.um
    assert u.allclose(per_um[0, 0], 1.0 * u.adu / entry["width"])
    assert u.allclose(entry["error_adu_per_um"][0, 1], 0.5 * u.adu / entry["width"])
    # the solution's bins ride along untouched, for resampling downstream
    assert u.allclose(entry["bins"]["wavel_lo"], solution.wavel_lo)
    assert u.allclose(entry["bins"]["x_hi_pix"], solution.x_hi)


def test_apply_without_errors_gives_none(config):
    solution, x_col = _column_solution(config)
    entry = apply_wavel_solution(
        _fake_spectra(x_col.size), solution, x_col_pix={"output_3_dark": x_col}
    )["output_3_dark"]
    assert entry["error_adu"] is None and entry["error_adu_per_um"] is None


def test_apply_rejects_column_count_mismatch(config):
    solution, x_col = _column_solution(config)
    with pytest.raises(ValueError, match="columns"):
        apply_wavel_solution(
            _fake_spectra(x_col.size - 1), solution, x_col_pix={"output_3_dark": x_col}
        )


def test_apply_needs_column_positions(config):
    solution, x_col = _column_solution(config)
    with pytest.raises(ValueError, match="x_col_pix"):
        apply_wavel_solution(_fake_spectra(x_col.size), solution)


def test_wavel_at_x_interpolates_and_extrapolates_half_a_pixel(config):
    solution, x_col = _column_solution(config)
    law = DispersionLaw(config)
    edges = wavel_bin_edges_from_config(config)
    # geometric bins at constant pix per bin: log(lambda) is linear in x, so the
    # interpolation between column centres reproduces the law everywhere on the trace
    x = np.array([300.0, 300.5, 333.3, 365.9, 366.0])
    np.testing.assert_allclose(wavel_at_x(solution, x), law.wavel_at_x(x, edges))
    # more than half a pixel beyond the outermost column centres: off the trace
    assert np.all(np.isnan(wavel_at_x(solution, np.array([299.9, 366.1]))))


def test_wavel_at_x_needs_per_column_wavelengths(config):
    solution = WavelSolution.from_bin_edges(
        wavel_bin_edges_from_config(config), source="test"
    )
    with pytest.raises(ValueError, match="WAVEL_COL"):
        wavel_at_x(solution, np.array([300.5]))


def test_load_wavel_solution_reads_file_once(config):
    instr = InstrumentDepTerms(config, sources_astroph={}, sources_to_include=[])
    instr.define_dispersion(plot=False)  # writes the file
    solution = instr.load_wavel_solution()
    assert solution.source == config["extraction"]["file_name_wavel_solution_write"]
    assert instr.load_wavel_solution() is solution  # cached
    ref = instr.output_channels["output_1_bright"]
    assert u.allclose(solution.wavel_cen, ref.bin_centers)


def test_load_wavel_solution_falls_back_to_channel_bins(config, tmp_path, caplog):
    config["extraction"]["file_name_wavel_solution_write"] = str(
        tmp_path / "missing.fits"
    )
    instr = InstrumentDepTerms(config, sources_astroph={}, sources_to_include=[])
    with caplog.at_level("WARNING"):
        solution = instr.load_wavel_solution()
    assert "not found" in caplog.text
    assert solution.source == "channel bin edges"
    ref = instr.output_channels["output_1_bright"]
    assert u.allclose(solution.wavel_cen, ref.bin_centers)


def test_extraction_puts_spectra_on_wavelength_solution(config, tmp_path):
    # box_sum over the 3 trace rows (100-102, centre 101.5)
    config["extraction"]["profile_center_y_pix"] = "101.5"
    config["extraction"]["profile_sigma_y_pix"] = "0.5"
    config["extraction"]["box_half_height_pix"] = "1.5"
    instr = InstrumentDepTerms(config, sources_astroph={}, sources_to_include=[])
    instr.define_dispersion(plot=False)
    n_bins = len(instr.output_channels["output_1_bright"].bin_centers)
    for channel in instr.output_channels.values():
        channel.astroph_signal["star"] = {
            "flux_astro_1d_interpolated_ph_sec_pixel": np.linspace(1.0, 2.0, n_bins)
            * u.ph
            / (u.s * u.pix)
        }
    instr.expose_plus_detector_effects()
    instr.write_detector_readouts(str(tmp_path / "readouts.fits"))
    instr.write_true_readouts(angle_deg=0.0, qe=1.0)
    instr.extract_spectra_from_readouts(plot=False)

    assert set(instr.extracted_spectra_wavel) == set(instr.output_channels)
    entry = instr.extracted_spectra_wavel["output_3_dark"]
    x_col = entry["x_col_pix"]
    # one sample per trace column (66 = 30 bins x 2.2 columns)
    assert x_col.size == 66
    np.testing.assert_allclose(x_col, 300.5 + np.arange(66))
    assert u.allclose(entry["wavel"], wavel_at_x(instr.wavel_solution, x_col) * u.um)
    assert entry["spectra_adu"]["star"].shape == (1, 2, 66)
    assert u.allclose(
        entry["spectra_adu_per_um"]["star"],
        entry["spectra_adu"]["star"] / entry["width"],
    )

    # the channel's one physical spectrum (from the true readout), in two forms
    extracted = instr.extracted_spectra_adu["output_3_dark"]
    channel = instr.output_channels["output_3_dark"]
    assert channel.extracted_spectra_adu is extracted
    per_column, binned = extracted["per_column"], extracted["binned"]
    assert u.allclose(per_column["adu"], channel.extracted_readout_adu)
    assert u.allclose(per_column["wavel"], entry["wavel"])
    # one source only: the true readout's spectrum is that source's
    assert u.allclose(per_column["adu"], entry["spectra_adu"]["star"])
    assert binned["adu"].shape == (1, 2, n_bins)
    assert u.allclose(binned["wavel"], instr.wavel_solution.wavel_cen)
    np.testing.assert_allclose(binned["coverage"], 1.0)
    # flux conserving: the bins span exactly the trace columns
    assert u.allclose(binned["adu"].sum(axis=-1), per_column["adu"].sum(axis=-1))


def test_extraction_needs_true_readouts(config, tmp_path):
    config["extraction"]["profile_center_y_pix"] = "101.5"
    config["extraction"]["profile_sigma_y_pix"] = "0.5"
    instr = InstrumentDepTerms(config, sources_astroph={}, sources_to_include=[])
    instr.define_dispersion(plot=False)
    instr.expose_plus_detector_effects()
    instr.write_detector_readouts(str(tmp_path / "readouts.fits"))
    with pytest.raises(ValueError, match="write_true_readouts"):
        instr.extract_spectra_from_readouts(plot=False)


class TestRebinColumnsToWavelBins:
    def test_aligned_bins_sum_columns(self):
        values = np.array([[1.0, 2.0, 3.0, 4.0]])
        edges = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        binned, err, cov = rebin_columns_to_wavel_bins(
            values, edges[:-1], edges[1:], np.array([1.0, 3.0]), np.array([3.0, 5.0])
        )
        np.testing.assert_allclose(binned, [[3.0, 7.0]])
        np.testing.assert_allclose(cov, 1.0)
        assert err is None

    def test_mid_column_edges_split_by_wavelength_overlap(self):
        values = np.array([2.0, 4.0])
        col_lo, col_hi = np.array([0.0, 1.0]), np.array([1.0, 3.0])
        binned, _, _ = rebin_columns_to_wavel_bins(
            values, col_lo, col_hi, np.array([0.0, 0.5]), np.array([0.5, 3.0])
        )
        # half of column 0 in each bin; all of column 1 in the second
        np.testing.assert_allclose(binned, [1.0, 1.0 + 4.0])
        assert np.isclose(binned.sum(), values.sum())

    def test_constant_density_gives_counts_proportional_to_width(self):
        col_edges = np.geomspace(5.0, 10.0, 41)
        density = 3.0  # ADU per um
        values = density * np.diff(col_edges)
        bin_edges = np.geomspace(5.0, 10.0, 8)
        binned, _, _ = rebin_columns_to_wavel_bins(
            values, col_edges[:-1], col_edges[1:], bin_edges[:-1], bin_edges[1:]
        )
        np.testing.assert_allclose(binned, density * np.diff(bin_edges))

    def test_decreasing_wavelength_and_nan_columns(self):
        values = np.array([np.nan, 1.0, 1.0])
        col_lo = np.array([np.nan, 2.0, 1.0])
        col_hi = np.array([np.nan, 1.0, 0.0])
        binned, _, cov = rebin_columns_to_wavel_bins(
            values, col_lo, col_hi, np.array([0.0]), np.array([2.0])
        )
        np.testing.assert_allclose(binned, [2.0])
        np.testing.assert_allclose(cov, [1.0])

    def test_partially_covered_bin_is_nan(self, caplog):
        values = np.array([1.0, 1.0])
        with caplog.at_level("WARNING"):
            binned, err, cov = rebin_columns_to_wavel_bins(
                values,
                np.array([0.0, 1.0]),
                np.array([1.0, 2.0]),
                np.array([0.0, 1.5]),
                np.array([1.0, 2.5]),
                error=np.array([0.1, 0.1]),
            )
        np.testing.assert_allclose(cov, [1.0, 0.5])
        assert binned[0] == 1.0 and np.isnan(binned[1])
        assert np.isnan(err[1])
        assert "not fully covered" in caplog.text

    def test_error_propagation(self):
        values = np.ones((2, 3))
        error = np.array([[0.3, 0.4, 0.0], [1.0, 1.0, 1.0]])
        binned, err, _ = rebin_columns_to_wavel_bins(
            values,
            np.array([0.0, 1.0, 2.0]),
            np.array([1.0, 2.0, 3.0]),
            np.array([0.0, 2.0]),
            np.array([2.0, 3.0]),
            error=error,
        )
        np.testing.assert_allclose(err, [[0.5, 0.0], [np.sqrt(2.0), 1.0]])


def test_plot_extracted_spectra_writes_png(config, tmp_path):
    solution, x_col = _column_solution(config)
    names = ["output_1_bright", "output_2_bright", "output_3_dark"]
    spectra = {
        name: {
            "star": np.ones((1, 2, x_col.size)) * u.adu,
            "instrum_systematics": np.zeros((1, 2, x_col.size)) * u.adu,
        }
        for name in names
    }
    errors = {"output_3_dark": {"error": np.full((1, 2, x_col.size), 0.1) * u.adu}}
    out = tmp_path / "extracted_spectra_angle_000.00.png"
    plot_extracted_spectra(
        apply_wavel_solution(
            spectra, solution, errors, x_col_pix={name: x_col for name in names}
        ),
        config,
        str(out),
        dc_rates=[0.1],
        angle_deg=0.0,
        extraction_method="box_sum",
    )
    assert out.exists() and out.stat().st_size > 0
