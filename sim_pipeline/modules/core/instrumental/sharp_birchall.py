"""
Sharp & Birchall (2010, PASA 27, 91) optimal extraction of spectra from a 2D readout.

Ported from glint-control/sharp_birchall_extraction/utils/backbone_classes.py
(``Extractor``), keeping the matrix maths and the per-column solve, without the
file I/O, plotting and multiprocessing of the original.

Notation (as in the original): for each detector column k, the pixels along the
column (index j) are modelled as a sum of spectral profiles phi_i (index i) with
fluxes eta_i. Dispersion runs along x, so each column is one spectral element.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import logging

import numpy as np

logger = logging.getLogger(__name__)


def floor_variance(variance: np.ndarray) -> np.ndarray:
    """Replace zero/negative (finite) variances with the median of the positive ones,
    so no pixel gets infinite weight. Non-finite variances (bad pixels) are left
    NaN: the extraction masks those pixels out.
    """
    variance = np.asarray(variance, dtype=float).copy()
    finite = np.isfinite(variance)
    good = finite & (variance > 0)
    if not good.any():
        raise ValueError("Variance image has no positive finite values")
    variance[finite & ~good] = np.median(variance[good])
    variance[~finite] = np.nan
    return variance


class SharpBirchallExtractor:
    """
    Readout-independent parts of the extraction, built once for a profile set and
    a variance image; ``extract`` then needs only the data frame.

    Args:
        profiles: (n_spec, ny, nx) spectral profiles, each normalized so it sums to
            1 down each illuminated column (so eta is the column's total flux).
        variance: (ny, nx) per-pixel variance, in the data's units squared. Pixels
            with a non-finite variance (bad pixels) are masked: they get zero
            weight and are left out of the fit, so each column's flux comes from
            its good pixels only. A column with profile weight but no good pixel
            gets NaN flux and variance (nothing is filled in).
        read_noise: read noise (data units, rms), used only for vark (Eqn 19).
        min_good_profile_fraction: a spectrum's column is also NaN when its good
            pixels carry less than this fraction of the column's profile (sum of
            phi over the good pixels / over all pixels); otherwise a column that
            lost its core pixels would be fit from the profile's far wings, with a
            meaningless flux and enormous variance. 0: only columns with no good
            pixel at all are NaN.
    """

    def __init__(
        self,
        profiles: np.ndarray,
        variance: np.ndarray,
        read_noise: float = 0.0,
        min_good_profile_fraction: float = 0.0,
    ) -> None:
        self.phi = np.asarray(profiles, dtype=float)  # (i, j, k) = (spec, y, x)
        if self.phi.ndim != 3:
            raise ValueError("profiles must have shape (n_spec, ny, nx)")
        self.num_spec = self.phi.shape[0]
        self.variance = floor_variance(variance)
        self.n_rd = float(read_noise)

        # good (unmasked) pixels: finite variance
        self.good = np.isfinite(self.variance)
        # S^-2, zero on masked pixels (they drop out of every sum below)
        self.S_inv_squared = np.zeros_like(self.variance)
        self.S_inv_squared[self.good] = 1.0 / self.variance[self.good]
        phi_S = self.phi * self.S_inv_squared
        phi_T = np.transpose(self.phi, (1, 0, 2))
        phi_good = self.phi * self.good

        # Sharp+ Eqn. 9: C_il = sum_j phi_ij phi_lj / S_j^2, per column k
        self.c_matrix = np.einsum("ijk,jlk->ilk", phi_S, phi_T)
        # Sharp+ Eqn. 19: C'_il = sum_j phi_ij phi_lj ; b'_i = sum_j phi_ij (S_j^2 -
        # n_rd^2), over the good pixels
        self.c_mat_prime = np.einsum("ijk,jlk->ilk", phi_good, phi_T)
        self.b_mat_prime = np.einsum(
            "ijk,jk->ik",
            phi_good,
            np.where(self.good, self.variance, 0.0) - self.n_rd**2 * self.good,
        )
        # (n_spec, nx): spectra with profile weight in a column but (almost) none
        # of it on good pixels; their flux and variance are NaN
        profile_sum = np.abs(self.phi).sum(axis=1)
        good_sum = np.abs(phi_good).sum(axis=1)
        has_profile = profile_sum > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            self.good_profile_fraction = np.where(
                has_profile, good_sum / profile_sum, np.nan
            )
        self.masked_out = has_profile & (
            (good_sum == 0)
            | (self.good_profile_fraction < float(min_good_profile_fraction))
        )

        # Per-column pseudo-inverses (minimum-norm least-squares solutions, as the
        # original's per-column lstsq), stacked as (n_cols, n_spec, n_spec)
        self._c_pinv = self._pinv_per_column(self.c_matrix)
        c_prime_pinv = self._pinv_per_column(self.c_mat_prime)

        # 1-sigma^2 on eta: diag(C^-1); includes every term in the variance image
        self.var_flux = np.einsum("kii->ik", self._c_pinv)  # (n_spec, n_cols)
        # vark (Eqn 19): estimated signal variance of each spectrum (read noise
        # removed);
        # independent of the data frame, so solved once here
        self.vark = np.einsum("kil,lk->ik", c_prime_pinv, self.b_mat_prime)
        self.var_flux[self.masked_out] = np.nan
        self.vark[self.masked_out] = np.nan

    def _pinv_per_column(self, matrix: np.ndarray) -> np.ndarray:
        stacked = np.moveaxis(matrix, -1, 0)  # (n_cols, n_spec, n_spec)
        try:
            return np.linalg.pinv(stacked)
        except np.linalg.LinAlgError:
            out = np.full_like(stacked, np.nan)
            for k, mat in enumerate(stacked):
                try:
                    out[k] = np.linalg.pinv(mat)
                except np.linalg.LinAlgError:
                    logger.warning("Sharp & Birchall solve failed in column %d", k)
            return out

    def extract(self, D: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract the spectra from one data frame.

        Args:
            D: (ny, nx) data frame, or (n_frames, ny, nx) frames sharing this variance.

        Returns:
            flux: (n_spec, nx), or (n_frames, n_spec, nx)
            var_flux: (n_spec, nx) variance of flux, diag(C^-1)
            vark: (n_spec, nx) Eqn 19 signal-variance estimate
        """
        D = np.asarray(D, dtype=float)
        single = D.ndim == 2
        frames = D[np.newaxis] if single else D

        # Sharp+ Eqn. 10: b_i = sum_j phi_ij D_j / S_j^2, per column k; masked
        # pixels contribute nothing (a NaN at an unmasked pixel propagates)
        weighted = np.where(self.good, frames * self.S_inv_squared, 0.0)
        b = np.einsum("ijk,fjk->fik", self.phi, weighted)
        flux = np.einsum("kil,flk->fik", self._c_pinv, b)
        flux[:, self.masked_out] = np.nan

        return (flux[0] if single else flux), self.var_flux, self.vark


def rebin_columns_to_bins(
    fraction: np.ndarray, flux: np.ndarray, var: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Rebin per-column values into wavelength bins.

    Args:
        fraction: (n_bins, nx) share of each column's footprint belonging to each bin
        flux: (..., nx) per-column flux
        var: (..., nx) per-column variance, or None

    Returns: flux_b = fraction @ flux, and var_b = fraction**2 @ var (or None)
    """
    flux_b = np.asarray(flux) @ fraction.T
    var_b = None if var is None else np.asarray(var) @ (fraction**2).T
    return flux_b, var_b
