"""S/N cube dataclass and persistence helpers."""

import matplotlib.pyplot as plt
import configparser
import json
import logging
import pickle
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Union

import h5py
import numpy as np

from ...utils.helpers.formatting import format_plot_title
from ...utils.types import ConfigLike

logger = logging.getLogger(__name__)


@dataclass
class S2NCube:
    """S/N on a (wavelength, dark current, QE) grid plus plot metadata.

    snr / snr_tot: the empirical S/N, measured from the noisy chopped time series
    (the final data product). snr_analytic / snr_tot_analytic: the analytic
    matched-filter S/N of the same readouts, a check (None in cubes made before it
    existed).
    """

    snr: np.ndarray
    wavelength: np.ndarray
    wavel_bin_width: np.ndarray
    wavel_bin_edges: np.ndarray
    dark_current: np.ndarray
    qe: np.ndarray
    snr_tot: np.ndarray
    base_titles: np.ndarray
    title_context: str
    sources_context: str
    read_dir: str
    n_angles: int
    n_int_per_angle: int
    t_int_frame: float
    n_int_total: float
    config: Dict[str, Dict[str, str]] = field(default_factory=dict)
    snr_analytic: Optional[np.ndarray] = None
    snr_tot_analytic: Optional[np.ndarray] = None


def _config_to_dict(config: ConfigLike) -> Dict[str, Dict[str, str]]:
    if isinstance(config, configparser.ConfigParser):
        return {section: dict(config[section]) for section in config.sections()}
    return {
        section: dict(values)
        for section, values in config.items()
        if isinstance(values, dict)
    }


def save_s2n_cube(
    cube: S2NCube,
    output_path: Union[str, Path],
    *,
    file_format: Literal["hdf5", "pickle", "both"] = "hdf5",
) -> List[str]:
    """
    Save an S2NCube to disk.

    HDF5 layout:
      snr (n_wavel, n_dc, n_qe), snr_tot (n_dc, n_qe), coordinate arrays,
      base_titles (n_dc, n_qe), and string metadata for plot titles.
    """
    output_path = Path(output_path)
    saved_paths: List[str] = []

    if file_format in {"pickle", "both"}:
        pickle_path = (
            output_path
            if output_path.suffix == ".pkl"
            else output_path.with_suffix(".pkl")
        )
        pickle_path.parent.mkdir(parents=True, exist_ok=True)
        with open(pickle_path, "wb") as handle:
            pickle.dump(cube, handle, protocol=pickle.HIGHEST_PROTOCOL)
        saved_paths.append(str(pickle_path))
        logger.info("Saved S/N cube pickle to %s", pickle_path)

    if file_format in {"hdf5", "both"}:
        hdf5_path = (
            output_path
            if output_path.suffix in {".h5", ".hdf5"}
            else output_path.with_suffix(".hdf5")
        )
        hdf5_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(hdf5_path, "w") as handle:
            handle.create_dataset("snr", data=cube.snr, compression="gzip")
            handle.create_dataset("snr_tot", data=cube.snr_tot, compression="gzip")
            if cube.snr_analytic is not None:
                handle.create_dataset(
                    "snr_analytic", data=cube.snr_analytic, compression="gzip"
                )
            if cube.snr_tot_analytic is not None:
                handle.create_dataset(
                    "snr_tot_analytic", data=cube.snr_tot_analytic, compression="gzip"
                )
            handle.create_dataset("wavelength", data=cube.wavelength)
            handle.create_dataset("wavel_bin_width", data=cube.wavel_bin_width)
            handle.create_dataset("wavel_bin_edges", data=cube.wavel_bin_edges)
            handle.create_dataset("dark_current", data=cube.dark_current)
            handle.create_dataset("qe", data=cube.qe)

            base_titles_flat = np.array(
                [str(title) for title in cube.base_titles.ravel()],
                dtype=h5py.string_dtype(encoding="utf-8"),
            )
            handle.create_dataset(
                "base_titles", data=base_titles_flat.reshape(cube.base_titles.shape)
            )

            meta = handle.create_group("meta")
            meta.attrs["title_context"] = cube.title_context
            meta.attrs["sources_context"] = cube.sources_context
            meta.attrs["read_dir"] = cube.read_dir
            meta.attrs["n_angles"] = cube.n_angles
            meta.attrs["n_int_per_angle"] = cube.n_int_per_angle
            meta.attrs["t_int_frame"] = cube.t_int_frame
            meta.attrs["n_int_total"] = cube.n_int_total
            meta.attrs["axis_order"] = "wavelength, dark_current, qe"
            meta.attrs["config_json"] = json.dumps(cube.config)

            formatted_titles = np.empty(cube.base_titles.shape, dtype=object)
            for i_dc in range(cube.dark_current.size):
                for i_qe in range(cube.qe.size):
                    formatted_titles[i_dc, i_qe] = format_plot_title(
                        str(cube.base_titles[i_dc, i_qe]),
                        cube.config,
                    )
            formatted_flat = np.array(
                [str(title) for title in formatted_titles.ravel()],
                dtype=h5py.string_dtype(encoding="utf-8"),
            )
            meta.create_dataset(
                "formatted_plot_titles",
                data=formatted_flat.reshape(formatted_titles.shape),
            )

        saved_paths.append(str(hdf5_path))
        logger.info("Saved S/N cube HDF5 to %s", hdf5_path)

    return saved_paths


def read_s2n_cube_hdf5(path: Union[str, Path]) -> S2NCube:
    """
    Read an S/N cube HDF5 file written by ``save_s2n_cube``.

    The primary data array ``cube.snr`` has shape ``(n_wavelength, n_dc, n_qe)``
    with coordinate vectors ``cube.wavelength``, ``cube.dark_current``, and ``cube.qe``.
    """
    path = Path(path)
    if path.suffix not in {".h5", ".hdf5"}:
        raise ValueError(f"Expected an HDF5 path (.h5 / .hdf5), got: {path}")

    with h5py.File(path, "r") as handle:
        meta = handle["meta"]
        config = json.loads(meta.attrs["config_json"])
        return S2NCube(
            snr=np.array(handle["snr"]),
            wavelength=np.array(handle["wavelength"]),
            wavel_bin_width=np.array(handle["wavel_bin_width"]),
            wavel_bin_edges=np.array(handle["wavel_bin_edges"]),
            dark_current=np.array(handle["dark_current"]),
            qe=np.array(handle["qe"]),
            snr_tot=np.array(handle["snr_tot"]),
            base_titles=np.array(handle["base_titles"]).astype(str),
            title_context=str(meta.attrs["title_context"]),
            sources_context=str(meta.attrs["sources_context"]),
            read_dir=str(meta.attrs["read_dir"]),
            n_angles=int(meta.attrs["n_angles"]),
            n_int_per_angle=int(meta.attrs["n_int_per_angle"]),
            t_int_frame=float(meta.attrs["t_int_frame"]),
            n_int_total=float(meta.attrs["n_int_total"]),
            config=config,
            snr_analytic=(
                np.array(handle["snr_analytic"]) if "snr_analytic" in handle else None
            ),
            snr_tot_analytic=(
                np.array(handle["snr_tot_analytic"])
                if "snr_tot_analytic" in handle
                else None
            ),
        )


def merge_s2n_cubes(cubes: Sequence[S2NCube]) -> S2NCube:
    """
    Concatenate one or more S2NCube objects along the QE axis.

    Wavelength / dark-current grids must match. Resulting QE values are sorted
    ascending; duplicate QEs raise ``ValueError``.
    """
    cubes = list(cubes)
    if not cubes:
        raise ValueError("No S2NCube objects to merge")
    if len(cubes) == 1:
        return cubes[0]

    ref = cubes[0]
    for cube in cubes[1:]:
        if cube.snr.shape[:2] != ref.snr.shape[:2]:
            raise ValueError(
                "Cannot merge cubes with mismatched (wavelength, DC) shapes: "
                f"{ref.snr.shape} vs {cube.snr.shape}"
            )
        if not np.allclose(cube.wavelength, ref.wavelength):
            raise ValueError("Cannot merge cubes with mismatched wavelength grids")
        if not np.allclose(cube.dark_current, ref.dark_current):
            raise ValueError("Cannot merge cubes with mismatched dark-current grids")
        if not np.allclose(cube.wavel_bin_width, ref.wavel_bin_width):
            raise ValueError("Cannot merge cubes with mismatched wavel_bin_width")
        if not np.allclose(cube.wavel_bin_edges, ref.wavel_bin_edges):
            raise ValueError("Cannot merge cubes with mismatched wavel_bin_edges")

    snr = np.concatenate([c.snr for c in cubes], axis=2)
    snr_tot = np.concatenate([c.snr_tot for c in cubes], axis=1)
    base_titles = np.concatenate([c.base_titles for c in cubes], axis=1)
    qe = np.concatenate([c.qe for c in cubes])

    if qe.size != np.unique(qe).size:
        raise ValueError(f"Duplicate QE values when merging cubes: {qe}")

    order = np.argsort(qe, kind="mergesort")
    have_analytic = all(c.snr_analytic is not None for c in cubes)
    snr_analytic = (
        np.concatenate([c.snr_analytic for c in cubes], axis=2)[:, :, order]
        if have_analytic
        else None
    )
    snr_tot_analytic = (
        np.concatenate([c.snr_tot_analytic for c in cubes], axis=1)[:, order]
        if have_analytic and all(c.snr_tot_analytic is not None for c in cubes)
        else None
    )
    return S2NCube(
        snr=snr[:, :, order],
        wavelength=ref.wavelength,
        wavel_bin_width=ref.wavel_bin_width,
        wavel_bin_edges=ref.wavel_bin_edges,
        dark_current=ref.dark_current,
        qe=qe[order],
        snr_tot=snr_tot[:, order],
        base_titles=base_titles[:, order],
        title_context=ref.title_context,
        sources_context=ref.sources_context,
        read_dir=ref.read_dir,
        n_angles=ref.n_angles,
        n_int_per_angle=ref.n_int_per_angle,
        t_int_frame=ref.t_int_frame,
        n_int_total=ref.n_int_total,
        config=ref.config,
        snr_analytic=snr_analytic,
        snr_tot_analytic=snr_tot_analytic,
    )


def discover_s2n_cube_hdf5_files(directory: Union[str, Path]) -> List[Path]:
    """Return HDF5 cube paths in ``directory`` (prefers ``*s2n_cube.hdf5``)."""
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(
            f"Expected a directory of S/N cube HDF5 files: {directory}"
        )
    files = sorted(directory.glob("*s2n_cube.hdf5"))
    if not files:
        files = sorted(directory.glob("*.hdf5"))
    if not files:
        raise FileNotFoundError(f"No HDF5 S/N cube files found in {directory}")
    return files


def load_s2n_cube(
    path: Union[str, Path, Sequence[Union[str, Path]]],
) -> S2NCube:
    """
    Load an S2NCube from pickle, HDF5, a directory of per-QE HDF5 cubes, or a
    sequence of cube paths (merged along the QE axis).
    """
    if not isinstance(path, (str, Path)) and isinstance(path, Sequence):
        paths = [Path(p) for p in path]
        if not paths:
            raise ValueError("Empty path sequence for load_s2n_cube")
        return merge_s2n_cubes([load_s2n_cube(p) for p in paths])

    path = Path(path)
    if path.is_dir():
        return merge_s2n_cubes(
            [read_s2n_cube_hdf5(p) for p in discover_s2n_cube_hdf5_files(path)]
        )
    if path.suffix == ".pkl":
        with open(path, "rb") as handle:
            return pickle.load(handle)
    return read_s2n_cube_hdf5(path)
