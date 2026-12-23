import time

import numpy as np
from scipy.interpolate import RectBivariateSpline

from valis import warp_tools


def _full_fit(dx, dy, qr, qc):
    n_r, n_c = dx.shape
    gr, gc = np.arange(n_r), np.arange(n_c)
    fdx = RectBivariateSpline(gr, gc, dx, bbox=[0, n_r, 0, n_c])
    fdy = RectBivariateSpline(gr, gc, dy, bbox=[0, n_r, 0, n_c])
    return fdx(qr, qc, grid=False), fdy(qr, qc, grid=False)


def _field(n_r=700, n_c=900, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n_r, 0:n_c]
    dx = 5*np.sin(xx/40) + rng.normal(0, 0.1, (n_r, n_c))
    dy = 3*np.cos(yy/55) + rng.normal(0, 0.1, (n_r, n_c))
    return dx, dy


def test_windowed_spline_matches_full_fit_with_nan_and_inf_points():
    dx, dy = _field()
    qr = np.array([10.5, 690.2, np.nan, 350.0, np.inf, -20.0, 5.0, np.nan])
    qc = np.array([12.3, 880.1, 400.0, np.nan, 450.0, 30.0, -np.inf, np.nan])
    exp_dx, exp_dy = _full_fit(dx, dy, qr, qc)
    got_dx, got_dy = warp_tools._eval_displacement_spline(dx, dy, qr, qc, dx.shape)
    np.testing.assert_allclose(got_dx, exp_dx, rtol=0, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(got_dy, exp_dy, rtol=0, atol=1e-9, equal_nan=True)
    assert np.isnan(got_dx[[2, 3, 7]]).all()


def test_nan_points_do_not_force_a_full_field_fit():
    dx, dy = _field(2500, 2500)
    qr = np.array([np.nan, 100.0, 2400.0])
    qc = np.array([np.nan, 100.0, 2400.0])
    t = time.perf_counter()
    warp_tools._eval_displacement_spline(dx, dy, qr, qc, dx.shape)
    # A full fit of a 2500x2500 field takes several seconds; windows take milliseconds
    assert time.perf_counter() - t < 1.0
