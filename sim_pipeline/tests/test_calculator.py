"""
Unit tests for S/N cube assembly from HDF5 pipeline outputs.
"""

# pytest fixtures are injected by argument name
# pylint: disable=redefined-outer-name

import pickle
import re
from unittest.mock import patch

import h5py
import numpy as np
import pytest

from modules.core.calculator.s2n_cube import (
    S2NCube,
    load_s2n_cube,
    merge_s2n_cubes,
    read_s2n_cube_hdf5,
    save_s2n_cube,
)
from modules.core.calculator.snr_from_hdf5 import (
    analytic_snr_per_bin,
    build_s2n_cube_from_hdf5,
    calculate_s2n_post_rotation,
    chopped,
    empirical_snr_per_bin,
    read_chopped_time_series,
    total_snr,
)
from modules.utils.helpers.hdf5_io import (
    BIN_WAVEL_CEN_KEY,
    BIN_WAVEL_HI_KEY,
    BIN_WAVEL_LO_KEY,
    ELECTRONS_KEY,
    EXTRACTED_BINNED_ERROR_ANALYTIC_KEY,
    EXTRACTED_BINNED_KEY,
    _extracted_group_name,
)
from modules.utils.helpers.keys import format_angle_qe_hdf5_name

PLANET = "exoplanet_model_10pc"


def _write_angle_hdf5(
    path,
    *,
    angle_deg,
    qe=0.70,
    dc_rates=(0.0,),
    planet3,
    planet4,
    measured3=None,
    measured4=None,
    sigma3=1.0,
    sigma4=1.0,
):
    """
    One angle file in the record_info_at_angle_and_qe layout, with one readout and
    one wavelength bin per detector column (columns [10, 11], [11, 12], ...; bins the
    same), so the planet's per-column counts equal its binned counts. Values are
    electrons (n_bins,) per DC value.
    """
    n_bins = len(planet3)
    lo = 10.0 + np.arange(n_bins)
    hi = lo + 1.0
    n_dc = len(dc_rates)

    def per_dc(values):
        return np.broadcast_to(
            np.asarray(values, dtype=float), (n_dc, 1, n_bins)
        ).copy()

    with h5py.File(path, "w") as handle:
        group = handle.create_group(_extracted_group_name(qe))
        group.attrs["angle_deg"] = float(angle_deg)
        group.attrs["n_readouts"] = 1
        group.create_dataset("dc_rates", data=np.asarray(dc_rates, dtype=float))
        group.create_dataset("lower_edge", data=lo)
        group.create_dataset("upper_edge", data=hi)
        group.create_dataset(BIN_WAVEL_LO_KEY, data=lo)
        group.create_dataset(BIN_WAVEL_CEN_KEY, data=0.5 * (lo + hi))
        group.create_dataset(BIN_WAVEL_HI_KEY, data=hi)
        for ch, planet, measured, sigma in (
            ("output_3_dark", planet3, measured3, sigma3),
            ("output_4_dark", planet4, measured4, sigma4),
        ):
            e_group = group.create_group(ch).create_group(ELECTRONS_KEY)
            e_group.create_dataset(PLANET, data=per_dc(planet))
            e_group.create_dataset("star", data=per_dc(np.full(n_bins, 1e3)))
            e_group.create_dataset(
                EXTRACTED_BINNED_KEY,
                data=per_dc(planet if measured is None else measured),
            )
            e_group.create_dataset(
                EXTRACTED_BINNED_ERROR_ANALYTIC_KEY, data=per_dc(np.full(n_bins, sigma))
            )


@pytest.fixture
def s2n_config(tmp_path):
    """Config with the detector and plotting settings the S/N code reads."""
    return {
        "dirs": {"save_s2n_data_unique_dir": str(tmp_path / "out") + "/"},
        "detector": {"gain": "2.0", "quantum_efficiency": "0.7"},
        "observation": {
            "t_int_frame": "10",
            "N_angles": "2",
            "N_int_per_angle": "1",
        },
        "plotting": {"title_context": ""},
    }


@pytest.fixture
def patch_plotting():
    """Patch out S/N plotting so tests write no figures."""
    with patch("modules.viz.snr.plt.savefig"), patch(
        "modules.viz.snr.plt.figure"
    ), patch("modules.viz.snr.plt.clf"), patch("modules.viz.snr.plt.stairs"), patch(
        "modules.viz.snr.plt.tight_layout"
    ), patch(
        "modules.viz.snr.plt.close"
    ):
        yield


@pytest.fixture
def two_angle_dir(tmp_path):
    read_dir = tmp_path / "hdf5"
    read_dir.mkdir()
    # chopped planet: angle 0 -> [3, 1] - [1, 0] = [2, 1]; angle 90 -> [0, 4] - [3, 2]
    _write_angle_hdf5(
        read_dir / format_angle_qe_hdf5_name(0.0, 0.70),
        angle_deg=0.0,
        planet3=[3.0, 1.0],
        planet4=[1.0, 0.0],
        sigma3=1.0,
        sigma4=2.0,
    )
    _write_angle_hdf5(
        read_dir / format_angle_qe_hdf5_name(90.0, 0.70),
        angle_deg=90.0,
        planet3=[0.0, 4.0],
        planet4=[3.0, 2.0],
        sigma3=1.0,
        sigma4=2.0,
    )
    return read_dir


class TestAnalyticSnr:
    def test_matched_filter_formula(self):
        planet = np.array([[2.0, 1.0], [-3.0, 2.0]])
        variance = np.array([[5.0, 5.0], [5.0, 20.0]])
        expected = np.sqrt([(4 + 9) / 5.0, 1 / 5.0 + 4 / 20.0])
        assert np.allclose(analytic_snr_per_bin(planet, variance), expected)

    def test_zero_variance_and_nan_bins_are_nan(self):
        planet = np.array([[1.0, np.nan, 1.0]])
        variance = np.array([[0.0, 1.0, 1.0]])
        snr = analytic_snr_per_bin(planet, variance)
        assert np.isnan(snr[0]) and np.isnan(snr[1]) and snr[2] == pytest.approx(1.0)

    def test_total_snr_ignores_nan(self):
        assert total_snr(np.array([3.0, np.nan, 4.0])) == pytest.approx(5.0)
        assert np.isnan(total_snr(np.array([np.nan])))

    def test_empirical_is_a_nan_stub(self, caplog):
        with caplog.at_level("WARNING"):
            snr = empirical_snr_per_bin(np.ones((4, 3)), np.ones((4, 3)), np.zeros(4))
        assert snr.shape == (3,) and np.all(np.isnan(snr))
        assert "stub" in caplog.text


class TestReadChoppedTimeSeries:
    def test_stacks_angles_in_order_and_chops(self, two_angle_dir):
        series = read_chopped_time_series(str(two_angle_dir), qe=0.70)
        assert list(series["angle_deg"]) == [0.0, 90.0]
        assert series["planet_components"] == [PLANET]
        chop = chopped(series, 0)
        assert np.allclose(chop["planet"], [[2.0, 1.0], [-3.0, 2.0]])
        assert np.allclose(chop["variance_analytic"], 5.0)
        # measured = planet in these files
        assert np.allclose(chop["measured"], chop["planet"])

    def test_filters_by_qe(self, tmp_path):
        read_dir = tmp_path / "hdf5"
        read_dir.mkdir()
        for qe, value in ((0.60, 1.0), (0.70, 5.0)):
            _write_angle_hdf5(
                read_dir / format_angle_qe_hdf5_name(0.0, qe),
                angle_deg=0.0,
                qe=qe,
                planet3=[value],
                planet4=[0.0],
            )
        series = read_chopped_time_series(str(read_dir), qe=0.70)
        assert np.allclose(chopped(series, 0)["planet"], [[5.0]])
        with pytest.raises(FileNotFoundError):
            read_chopped_time_series(str(read_dir), qe=0.50)


class TestBuildS2nCube:
    def test_cube_holds_empirical_stub_and_analytic_check(
        self, two_angle_dir, s2n_config
    ):
        cube = build_s2n_cube_from_hdf5(str(two_angle_dir), s2n_config)
        assert list(cube.qe) == [0.7]
        assert cube.snr.shape == (2, 1, 1)
        assert np.all(np.isnan(cube.snr))
        expected = np.sqrt([(4 + 9) / 5.0, (1 + 4) / 5.0])
        assert np.allclose(cube.snr_analytic[:, 0, 0], expected)
        assert cube.snr_tot_analytic[0, 0] == pytest.approx(
            np.sqrt(np.sum(expected**2))
        )
        assert np.allclose(cube.wavel_bin_edges, [10.0, 11.0, 12.0])

    def test_one_slice_per_dc_value(self, tmp_path, s2n_config):
        read_dir = tmp_path / "hdf5"
        read_dir.mkdir()
        _write_angle_hdf5(
            read_dir / format_angle_qe_hdf5_name(0.0, 0.70),
            angle_deg=0.0,
            dc_rates=(0.0, 0.1),
            planet3=[2.0],
            planet4=[0.0],
        )
        cube = build_s2n_cube_from_hdf5(str(read_dir), s2n_config)
        assert np.allclose(cube.dark_current, [0.0, 0.1])
        assert cube.snr_analytic.shape == (1, 2, 1)

    @pytest.mark.usefixtures("patch_plotting")
    def test_calculate_prints_totals_and_saves_cube(
        self, two_angle_dir, s2n_config, tmp_path, capsys
    ):
        save_dir = tmp_path / "snr"
        save_dir.mkdir()
        cube = calculate_s2n_post_rotation(
            str(two_angle_dir), config=s2n_config, save_cube_path_stem=str(save_dir)
        )
        out = capsys.readouterr().out
        match = re.search(
            r"SNR_tot for dc_00\.000_qe_0\.70: nan \(analytic check ([0-9.]+)\)", out
        )
        assert match is not None
        assert float(match.group(1)) == pytest.approx(cube.snr_tot_analytic[0, 0])
        restored = read_s2n_cube_hdf5(save_dir / "qe_0.70_s2n_cube.hdf5")
        assert np.allclose(restored.snr_analytic, cube.snr_analytic)


def _make_sample_s2n_cube(read_dir: str = "/tmp/hdf5_in") -> S2NCube:
    wavelength = np.array([10.0, 11.0])
    wavel_bin_width = np.array([0.5, 0.5])
    wavel_bin_edges = np.array([9.75, 10.25, 11.25])
    dark_current = np.array([0.0, 0.1])
    qe = np.array([0.6, 0.7])
    snr = np.arange(8, dtype=float).reshape(2, 2, 2)
    snr_tot = np.array([[1.0, 2.0], [3.0, 4.0]])
    base_titles = np.array(
        [["title_a", "title_b"], ["title_c", "title_d"]], dtype=object
    )
    return S2NCube(
        snr=snr,
        wavelength=wavelength,
        wavel_bin_width=wavel_bin_width,
        wavel_bin_edges=wavel_bin_edges,
        dark_current=dark_current,
        qe=qe,
        snr_tot=snr_tot,
        base_titles=base_titles,
        title_context="t_int_frame = 10.0 s",
        sources_context="star",
        read_dir=read_dir,
        n_angles=4,
        n_int_per_angle=1,
        t_int_frame=10.0,
        n_int_total=40.0,
        config={"detector": {"gain": "2.0"}, "plotting": {"title_context": ""}},
    )


class TestSaveS2nCube:
    def test_save_hdf5_roundtrip(self, tmp_path):
        cube = _make_sample_s2n_cube(read_dir=str(tmp_path / "hdf5_in"))
        out_path = tmp_path / "s2n_cube"

        saved = save_s2n_cube(cube, out_path, file_format="hdf5")

        assert saved == [str(out_path.with_suffix(".hdf5"))]
        restored = read_s2n_cube_hdf5(saved[0])
        assert np.allclose(restored.snr, cube.snr)
        assert np.allclose(restored.snr_tot, cube.snr_tot)
        assert np.allclose(restored.wavelength, cube.wavelength)
        assert np.allclose(restored.dark_current, cube.dark_current)
        assert np.allclose(restored.qe, cube.qe)
        assert restored.title_context == cube.title_context
        assert restored.read_dir == cube.read_dir
        assert restored.n_angles == cube.n_angles
        assert restored.config == cube.config

    def test_save_pickle_roundtrip(self, tmp_path):
        cube = _make_sample_s2n_cube()
        out_path = tmp_path / "s2n_cube.pkl"

        saved = save_s2n_cube(cube, out_path, file_format="pickle")

        assert saved == [str(out_path)]
        with open(saved[0], "rb") as handle:
            restored = pickle.load(handle)
        assert np.allclose(restored.snr, cube.snr)
        assert restored.base_titles.tolist() == cube.base_titles.tolist()

    def test_save_both_formats(self, tmp_path):
        cube = _make_sample_s2n_cube()
        out_path = tmp_path / "s2n_cube"

        saved = save_s2n_cube(cube, out_path, file_format="both")

        assert saved == [
            str(out_path.with_suffix(".pkl")),
            str(out_path.with_suffix(".hdf5")),
        ]
        assert load_s2n_cube(saved[0]).snr.shape == cube.snr.shape
        assert load_s2n_cube(saved[1]).snr_tot.shape == cube.snr_tot.shape

    def test_hdf5_writes_meta_and_formatted_titles(self, tmp_path):
        cube = _make_sample_s2n_cube()
        hdf5_path = tmp_path / "s2n_cube.hdf5"
        save_s2n_cube(cube, hdf5_path, file_format="hdf5")

        with h5py.File(hdf5_path, "r") as handle:
            meta = handle["meta"]
            assert meta.attrs["axis_order"] == "wavelength, dark_current, qe"
            assert meta.attrs["n_angles"] == cube.n_angles
            assert "formatted_plot_titles" in meta
            formatted = meta["formatted_plot_titles"][:].astype(str)
            assert formatted.shape == cube.base_titles.shape
            assert formatted[0, 0].startswith("title_a")


class TestMergeS2nCubes:
    def test_merge_along_qe_and_sort(self):
        cube_hi = _make_sample_s2n_cube()
        cube_hi.qe = np.array([0.9])
        cube_hi.snr = cube_hi.snr[:, :, 0:1] + 10.0
        cube_hi.snr_tot = cube_hi.snr_tot[:, 0:1] + 10.0
        cube_hi.base_titles = cube_hi.base_titles[:, 0:1]

        cube_lo = _make_sample_s2n_cube()
        cube_lo.qe = np.array([0.4])
        cube_lo.snr = cube_lo.snr[:, :, 0:1]
        cube_lo.snr_tot = cube_lo.snr_tot[:, 0:1]
        cube_lo.base_titles = cube_lo.base_titles[:, 0:1]

        merged = merge_s2n_cubes([cube_hi, cube_lo])
        assert merged.snr.shape == (2, 2, 2)
        assert np.allclose(merged.qe, [0.4, 0.9])
        assert np.allclose(merged.snr[:, :, 0], cube_lo.snr[:, :, 0])
        assert np.allclose(merged.snr[:, :, 1], cube_hi.snr[:, :, 0])

    def test_load_directory_of_per_qe_hdf5(self, tmp_path):
        for qe_val, offset in ((0.8, 8.0), (0.3, 3.0)):
            cube = _make_sample_s2n_cube()
            cube.qe = np.array([qe_val])
            cube.snr = cube.snr[:, :, 0:1] + offset
            cube.snr_tot = cube.snr_tot[:, 0:1] + offset
            cube.base_titles = cube.base_titles[:, 0:1]
            save_s2n_cube(
                cube,
                tmp_path / f"qe_{qe_val:04.2f}_s2n_cube.hdf5",
                file_format="hdf5",
            )

        merged = load_s2n_cube(tmp_path)
        assert merged.snr.shape == (2, 2, 2)
        assert np.allclose(merged.qe, [0.3, 0.8])
        assert np.allclose(
            merged.snr[:, :, 0], _make_sample_s2n_cube().snr[:, :, 0] + 3.0
        )
        assert np.allclose(
            merged.snr[:, :, 1], _make_sample_s2n_cube().snr[:, :, 0] + 8.0
        )

    def test_merge_rejects_duplicate_qe(self):
        a = _make_sample_s2n_cube()
        a.qe = np.array([0.5])
        a.snr = a.snr[:, :, 0:1]
        a.snr_tot = a.snr_tot[:, 0:1]
        a.base_titles = a.base_titles[:, 0:1]
        b = _make_sample_s2n_cube()
        b.qe = np.array([0.5])
        b.snr = b.snr[:, :, 0:1]
        b.snr_tot = b.snr_tot[:, 0:1]
        b.base_titles = b.base_titles[:, 0:1]
        with pytest.raises(ValueError, match="Duplicate QE"):
            merge_s2n_cubes([a, b])
