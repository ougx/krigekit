"""
test_varying_anisotropic_search.py
==================================
Per-target anisotropic neighbour search.

With ``varying_vgm=True`` and ``anisotropic_search=True`` every target (block)
searches with the ellipse of its own auto-variogram (first non-nugget
structure), on a k-d tree of raw coordinates with a per-query metric.

Wrong neighbours still give plausible maps, so these tests compare the
neighbour sets (``get_weights()["inear"]``) with brute force, using a NumPy
copy of ``calc_rotmat``.  Data sit far from the origin (except the
vertical-longest case) so that mistakes such as rotating a target twice
show up.  Random coordinates are continuous, so there are no distance ties.
"""

import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from krigekit import IndicatorKriging, Kriging, SpaceTimeKriging

X0, Y0 = 580000.0, 4395000.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def metric(az, dip=0.0, plunge=0.0, anis1=1.0, anis2=1.0, ndim=3):
    """NumPy copy of rotation.f90 calc_rotmat; upper-left ndim x ndim block."""
    m = np.diag([1.0 / anis1, 1.0, 1.0 / anis2])
    if abs(plunge) > 1e-20:
        a = np.radians(-plunge)
        s, c = np.sin(a), np.cos(a)
        m = m @ np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    if abs(dip) > 1e-20:
        a = np.radians(dip)
        s, c = np.sin(a), np.cos(a)
        m = m @ np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if abs(az) > 1e-20:
        a = np.radians(az)
        s, c = np.sin(a), np.cos(a)
        m = m @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return m[:ndim, :ndim]


def struct_metric(s, ndim):
    """Search matrix of one set_vgm_block structure (major axis scaled to 1)."""
    amaj = s["a_major"]
    a1 = s.get("a_minor1", amaj)
    a2 = s.get("a_minor2", a1)
    return metric(s.get("azimuth", 0.0), s.get("dip", 0.0), s.get("plunge", 0.0),
                  a1 / amaj, a2 / amaj, ndim)


def sqdist(coord, x, M):
    """Squared search distances |M (p - x)|^2 from x to every row of coord."""
    r = (coord - x) @ M.T
    return np.einsum("ij,ij->i", r, r)


def brute(coord, x, M, n):
    """Indices (0-based, sorted) of the n nearest rows of coord by |M (p - x)|."""
    d = sqdist(coord, x, M)
    return np.sort(np.argsort(d, kind="stable")[:n])


def brute_maxdist(coord, x, M, n, maxdist):
    """n nearest, then those within maxdist (what the solver keeps)."""
    d = sqdist(coord, x, M)
    order = np.argsort(d, kind="stable")[:n]
    return np.sort(order[d[order] <= maxdist ** 2])


def sector_brute(coord, x, M, nmax, ndim, maxdist=None, skip=None):
    """Python copy of the sector filter: nearest min(n, 2^ndim*nmax*4) by
    metric, then up to nmax per quadrant/octant of the rotated offsets."""
    d = sqdist(coord, x, M)
    ncand = min(len(coord), (2 ** ndim) * nmax * 4)
    cand = np.argsort(d, kind="stable")[:ncand]
    rx = M @ x
    counts = np.zeros(8, dtype=int)
    kept = []
    for idx in cand:
        if skip is not None and idx == skip:
            continue
        if maxdist is not None and d[idx] > maxdist ** 2:
            continue
        off = M @ coord[idx] - rx
        sec = int(off[0] < 0) + 2 * int(off[1] < 0)
        if ndim == 3:
            sec += 4 * int(off[2] < 0)
        if counts[sec] < nmax:
            counts[sec] += 1
            kept.append(idx)
    return np.sort(np.array(kept, dtype=int))


def neighbors(w, ib, ig=0):
    """0-based sorted neighbour indices of block ib, group ig."""
    n = int(w["nnear"][ib, ig])
    return np.sort(w["inear"][ib, ig, :n].astype(int) - 1)


def field(coord):
    v = 10.0 + np.sin(coord[:, 0] / 7000.0) + np.cos(coord[:, 1] / 9000.0)
    if coord.shape[1] == 3:
        v = v + coord[:, 2] / 300.0
    return v


def pts2d(rng, n, size=20000.0):
    return np.column_stack([X0 + rng.uniform(0, size, n), Y0 + rng.uniform(0, size, n)])


def wells3d(rng, nwell, ndepth, size=100000.0, depth=300.0):
    """nwell vertical wells, ndepth samples each, jittered so there are no ties."""
    xy = np.column_stack([X0 + rng.uniform(0, size, nwell), Y0 + rng.uniform(0, size, nwell)])
    z = np.linspace(0.0, depth, ndepth)[None, :] + rng.uniform(-1, 1, (nwell, ndepth))
    xyz = np.column_stack([np.repeat(xy, ndepth, axis=0), z.ravel()])
    return xyz + rng.uniform(-0.5, 0.5, xyz.shape) * [1, 1, 0]


def targets3d(rng, n, size=100000.0, depth=300.0):
    return np.column_stack([X0 + rng.uniform(0, size, n), Y0 + rng.uniform(0, size, n),
                            rng.uniform(0, depth, n)])


NUG = dict(vtype="nug", nugget=0.1, sill=0.0)


def solve_varying(coord, grid, structs, nmax, maxdist=None, sector=False,
                  aniso=True, nthread=1, **kw):
    """Varying-vgm kriging; structs[ib] is the list of structures of block ib."""
    ndim = coord.shape[1]
    k = Kriging(ndim=ndim, varying_vgm=True, anisotropic_search=aniso,
                store_weight=True, seed=1, **kw)
    k.set_obs(1, coord, field(coord))
    k.set_grid(grid)
    for ib, sl in enumerate(structs, 1):
        for s in sl:
            k.set_vgm_block(ib, 1, 1, **s)
    k.set_search(1, nmax=nmax, maxdist=maxdist, sector_search=sector)
    k.solve(nthread=nthread)
    return k


def check_brute(k, coord, grid, structs, nmax, maxdist=None):
    """Every block's neighbours equal brute force with its own matrix."""
    ndim = coord.shape[1]
    w = k.get_weights()
    for ib in range(len(grid)):
        M = struct_metric(structs[ib][-1], ndim)
        if maxdist is None:
            exp = brute(coord, grid[ib], M, nmax)
        else:
            exp = brute_maxdist(coord, grid[ib], M, nmax, maxdist)
        np.testing.assert_array_equal(neighbors(w, ib), exp, err_msg=f"block {ib}")
    return w


# ---------------------------------------------------------------------------
# The NumPy metric itself, checked by hand
# ---------------------------------------------------------------------------

def test_metric_helper_hand_cases():
    M = metric(90.0, anis1=0.1)
    assert np.sqrt(sqdist(np.array([[100.0, 0.0, 0.0]]), np.zeros(3), M))[0] == pytest.approx(100.0)
    assert np.sqrt(sqdist(np.array([[0.0, 100.0, 0.0]]), np.zeros(3), M))[0] == pytest.approx(1000.0)
    M = metric(0.0, dip=90.0, anis1=0.1, anis2=0.1)
    assert np.sqrt(sqdist(np.array([[0.0, 0.0, -100.0]]), np.zeros(3), M))[0] == pytest.approx(100.0)
    assert np.sqrt(sqdist(np.array([[0.0, 100.0, 0.0]]), np.zeros(3), M))[0] == pytest.approx(1000.0)


# ---------------------------------------------------------------------------
# T1-T6: correct neighbours
# ---------------------------------------------------------------------------

def test_t1_2d_random_azimuth_matches_brute_force():
    rng = np.random.default_rng(1)
    coord, grid = pts2d(rng, 5000), pts2d(rng, 200)
    structs = [[NUG, dict(vtype="sph", sill=1.0, a_major=3000.0, a_minor1=300.0,
                          azimuth=float(rng.uniform(0, 360)))] for _ in grid]
    k = solve_varying(coord, grid, structs, nmax=16)
    check_brute(k, coord, grid, structs, 16)


def test_t2_3d_wells_small_dip_matches_brute_force():
    rng = np.random.default_rng(2)
    coord, grid = wells3d(rng, 400, 25), targets3d(rng, 150)
    structs = [[NUG, dict(vtype="sph", sill=1.0, a_major=15000.0, a_minor1=5000.0,
                          a_minor2=30.0, azimuth=float(rng.uniform(0, 360)),
                          dip=float(rng.uniform(0, 3)))] for _ in grid]
    k = solve_varying(coord, grid, structs, nmax=16)
    check_brute(k, coord, grid, structs, 16)


def test_t3_3d_any_orientation_matches_brute_force():
    rng = np.random.default_rng(3)
    coord, grid = wells3d(rng, 400, 25), targets3d(rng, 150)
    structs = [[NUG, dict(vtype="sph", sill=1.0, a_major=15000.0, a_minor1=1500.0,
                          a_minor2=30.0, azimuth=float(rng.uniform(0, 360)),
                          dip=float(rng.uniform(-90, 90)),
                          plunge=float(rng.uniform(-90, 90)))] for _ in grid]
    k = solve_varying(coord, grid, structs, nmax=16)
    check_brute(k, coord, grid, structs, 16)


def test_t4_vertical_range_longest():
    """Ranges 100:100:10000.  Plain Euclidean branch skipping loses the
    upper group (500 m up, search distance ~5) behind the ring (10-12)."""
    rng = np.random.default_rng(4)
    upper = np.array([0.0, 0.0, 500.0]) + rng.uniform(-0.57, 0.57, (100, 3))
    r = rng.uniform(10.0, 12.0, 100)
    t = rng.uniform(0, 2 * np.pi, 100)
    ring = np.column_stack([r * np.cos(t), r * np.sin(t), rng.uniform(-1, 1, 100)])
    coord = np.vstack([ring, upper])          # upper group = indices 100..199
    grid = np.zeros((1, 3))
    s = dict(vtype="sph", sill=1.0, a_major=100.0, a_minor1=100.0, a_minor2=10000.0)
    k = solve_varying(coord, grid, [[s]], nmax=10)
    w = check_brute(k, coord, grid, [[s]], 10)
    assert np.all(neighbors(w, 0) >= 100)


def test_t5_2d_with_dip_and_plunge():
    """2D uses the upper-left 2x2 block of the 3x3 matrix; its inverse is not
    the 2x2 block of the 3x3 inverse when dip/plunge are non-zero."""
    rng = np.random.default_rng(5)
    coord, grid = pts2d(rng, 5000), pts2d(rng, 200)
    structs = [[dict(vtype="sph", sill=1.0, a_major=3000.0, a_minor1=600.0,
                     a_minor2=100.0, azimuth=float(rng.uniform(0, 360)),
                     dip=40.0, plunge=25.0)] for _ in grid]
    k = solve_varying(coord, grid, structs, nmax=16)
    check_brute(k, coord, grid, structs, 16)


def test_t6_same_location_different_azimuth():
    rng = np.random.default_rng(6)
    coord = pts2d(rng, 3000)
    x = pts2d(rng, 1)
    grid = np.vstack([x, x])
    structs = [[dict(vtype="sph", sill=1.0, a_major=3000.0, a_minor1=300.0, azimuth=az)]
               for az in (0.0, 90.0)]
    k = solve_varying(coord, grid, structs, nmax=16)
    w = check_brute(k, coord, grid, structs, 16)
    assert not np.array_equal(neighbors(w, 0), neighbors(w, 1))


# ---------------------------------------------------------------------------
# T7-T8 (+F2): agreement with the existing code
# ---------------------------------------------------------------------------

def test_t7_matches_fixed_ellipse_per_target():
    rng = np.random.default_rng(7)
    coord, grid = wells3d(rng, 100, 20), targets3d(rng, 20)
    structs = [[NUG, dict(vtype="sph", sill=1.0, a_major=15000.0, a_minor1=5000.0,
                          a_minor2=30.0, azimuth=float(rng.uniform(0, 360)),
                          dip=float(rng.uniform(0, 3)), plunge=float(rng.uniform(-5, 5)))]
               for _ in grid]
    kv = solve_varying(coord, grid, structs, nmax=16)
    wv = kv.get_weights()
    est_v, var_v = kv.get_results()
    for ib in range(len(grid)):
        s = structs[ib][1]
        kf = Kriging(ndim=3, anisotropic_search=True, store_weight=True, seed=1)
        kf.set_obs(1, coord, field(coord))
        kf.set_grid(grid[ib:ib + 1])
        kf.set_vgm(1, 1, **NUG)
        kf.set_vgm(1, 1, **s)
        kf.set_search(1, anis1=s["a_minor1"] / s["a_major"], anis2=s["a_minor2"] / s["a_major"],
                      azimuth=s["azimuth"], dip=s["dip"], plunge=s["plunge"], nmax=16)
        kf.solve(nthread=1)
        np.testing.assert_array_equal(neighbors(wv, ib), neighbors(kf.get_weights(), 0))
        est_f, var_f = kf.get_results()
        np.testing.assert_allclose(est_v[ib], est_f[0], rtol=1e-3)
        np.testing.assert_allclose(var_v[ib], var_f[0], rtol=1e-3)


def test_t8_isotropic_targets_match_isotropic_search():
    rng = np.random.default_rng(8)
    coord, grid = pts2d(rng, 3000), pts2d(rng, 100)
    structs = [[NUG, dict(vtype="exp", sill=1.0, a_major=float(rng.uniform(500, 5000)),
                          azimuth=float(rng.uniform(0, 360)))] for _ in grid]
    k_on = solve_varying(coord, grid, structs, nmax=16, aniso=True)
    k_off = solve_varying(coord, grid, structs, nmax=16, aniso=False)
    w_on, w_off = k_on.get_weights(), k_off.get_weights()
    for ib in range(len(grid)):
        np.testing.assert_array_equal(neighbors(w_on, ib), neighbors(w_off, ib))
    np.testing.assert_allclose(k_on.get_results()[0], k_off.get_results()[0], rtol=1e-10)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("sector", [False, True])
def test_fixed_ellipse_matches_brute_force(ndim, sector):
    """F2 kept as a permanent test: varying_vgm=False, anisotropic_search=True."""
    rng = np.random.default_rng(9)
    if ndim == 2:
        coord, grid = pts2d(rng, 3000), pts2d(rng, 60)
        ell = dict(anis1=0.2, anis2=1.0, azimuth=35.0, dip=0.0, plunge=0.0)
    else:
        coord, grid = wells3d(rng, 150, 20), targets3d(rng, 60)
        ell = dict(anis1=0.3, anis2=0.004, azimuth=35.0, dip=2.0, plunge=1.0)
    k = Kriging(ndim=ndim, anisotropic_search=True, store_weight=True, seed=1)
    k.set_obs(1, coord, field(coord))
    k.set_grid(grid)
    k.set_vgm(1, 1, "sph", sill=1.0, a_major=10000.0, a_minor1=10000.0 * ell["anis1"],
              a_minor2=10000.0 * ell["anis2"], azimuth=ell["azimuth"], dip=ell["dip"],
              plunge=ell["plunge"])
    k.set_search(1, nmax=8, sector_search=sector, **ell)
    k.solve(nthread=1)
    w = k.get_weights()
    M = metric(ell["azimuth"], ell["dip"], ell["plunge"], ell["anis1"], ell["anis2"], ndim)
    for ib in range(len(grid)):
        exp = (sector_brute(coord, grid[ib], M, 8, ndim) if sector
               else brute(coord, grid[ib], M, 8))
        np.testing.assert_array_equal(neighbors(w, ib), exp)


# ---------------------------------------------------------------------------
# T9-T15: every route in search_neighbors
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nmax", [20, 100])   # 20: tree; 100 >= nobs: no tree
def test_t9_maxdist_uses_each_targets_ellipse(nmax):
    rng = np.random.default_rng(10)
    t0 = np.array([X0 + 5000.0, Y0 + 5000.0])
    az0 = 30.0
    major = np.array([np.sin(np.radians(az0)), np.cos(np.radians(az0))])
    minor = np.array([np.cos(np.radians(az0)), -np.sin(np.radians(az0))])
    coord = np.vstack([t0 + rng.uniform(-3000, 3000, (40, 2)),
                       t0 + 500.0 * minor,      # index 40: search distance 5000
                       t0 + 500.0 * major])     # index 41: search distance 500
    grid = np.vstack([t0, t0 + rng.uniform(-2500, 2500, (10, 2))])
    azs = [az0] + list(rng.uniform(0, 360, 10))
    structs = [[dict(vtype="sph", sill=1.0, a_major=1000.0, a_minor1=100.0, azimuth=float(a))]
               for a in azs]
    k = solve_varying(coord, grid, structs, nmax=nmax, maxdist=1000.0)
    w = check_brute(k, coord, grid, structs, min(nmax, len(coord)), maxdist=1000.0)
    nb0 = neighbors(w, 0)
    assert 40 not in nb0 and 41 in nb0
    for ib in range(len(grid)):
        M = struct_metric(structs[ib][0], 2)
        assert np.all(sqdist(coord[neighbors(w, ib)], grid[ib], M) <= 1000.0 ** 2)


@pytest.mark.parametrize("ndim", [2, 3])
def test_t10_sector_search(ndim):
    rng = np.random.default_rng(11)
    if ndim == 2:
        coord, grid = pts2d(rng, 3000), pts2d(rng, 80)
        structs = [[NUG, dict(vtype="sph", sill=1.0, a_major=3000.0, a_minor1=500.0,
                              azimuth=float(rng.uniform(0, 360)))] for _ in grid]
    else:
        coord, grid = wells3d(rng, 200, 20), targets3d(rng, 80)
        structs = [[NUG, dict(vtype="sph", sill=1.0, a_major=15000.0, a_minor1=5000.0,
                              a_minor2=30.0, azimuth=float(rng.uniform(0, 360)),
                              dip=float(rng.uniform(0, 3)))] for _ in grid]
    nmax, maxdist = 3, (2500.0 if ndim == 2 else 12000.0)
    k = solve_varying(coord, grid, structs, nmax=nmax, maxdist=maxdist, sector=True)
    w = k.get_weights()
    for ib in range(len(grid)):
        M = struct_metric(structs[ib][1], ndim)
        exp = sector_brute(coord, grid[ib], M, nmax, ndim, maxdist=maxdist)
        np.testing.assert_array_equal(neighbors(w, ib), exp, err_msg=f"block {ib}")


def _sgsim_case(seed, nobs, nmax, maxdist, sector):
    rng = np.random.default_rng(seed)
    obs, grid = pts2d(rng, nobs, 10000.0), pts2d(rng, 60, 10000.0)
    nb = len(grid)
    structs = [dict(vtype="sph", sill=1.0, a_major=4000.0, a_minor1=800.0,
                    azimuth=float(rng.uniform(0, 360))) for _ in range(nb)]
    k = Kriging(ndim=2, nsim=1, varying_vgm=True, anisotropic_search=True,
                store_weight=True, seed=1)
    k.set_obs(1, obs, field(obs))
    k.set_grid(grid)
    k.set_sim(randpath=np.arange(1, nb + 1), sample=rng.standard_normal((nb, 1)))
    for ib, s in enumerate(structs, 1):
        k.set_vgm_block(ib, 1, 1, **s)
    k.set_search(1, nmax=nmax, maxdist=maxdist, sector_search=sector)
    k.solve(nthread=1)
    w = k.get_weights()
    for i in range(nb):
        pool = np.vstack([obs, grid[:i]])      # observations, then earlier nodes
        M = struct_metric(structs[i], 2)
        if sector:
            exp = sector_brute(pool, grid[i], M, nmax, 2, maxdist=maxdist)
        elif maxdist is None:
            exp = brute(pool, grid[i], M, min(nmax, len(pool)))
        else:
            exp = brute_maxdist(pool, grid[i], M, min(nmax, len(pool)), maxdist)
        got = np.concatenate([neighbors(w, i, 0), nobs + neighbors(w, i, 1)])
        np.testing.assert_array_equal(np.sort(got), exp, err_msg=f"node {i}")


@pytest.mark.parametrize("sector", [False, True])
def test_t11_sgsim(sector):
    _sgsim_case(12, nobs=40, nmax=8 if not sector else 2, maxdist=None, sector=sector)


def test_t12_sgsim_direct_route_with_maxdist():
    """4 observations: nodes 1-5 have <= 8 candidates and skip the tree."""
    _sgsim_case(13, nobs=4, nmax=8, maxdist=3000.0, sector=False)


def test_t13_cokriging_each_variable_its_own_ellipse():
    rng = np.random.default_rng(14)
    c1, c2, grid = pts2d(rng, 1500), pts2d(rng, 1200), pts2d(rng, 60)
    k = Kriging(ndim=2, nvar=2, varying_vgm=True, anisotropic_search=True,
                store_weight=True, seed=1)
    k.set_obs(1, c1, field(c1))
    k.set_obs(2, c2, field(c2) * 0.5)
    k.set_grid(grid)
    s1, s2 = [], []
    for ib in range(1, len(grid) + 1):
        az = float(rng.uniform(0, 360))
        a = dict(vtype="sph", a_major=3000.0, a_minor1=300.0, azimuth=az)
        b = dict(vtype="sph", a_major=2000.0, a_minor1=1000.0, azimuth=az + 90.0)
        k.set_vgm_block(ib, 1, 1, sill=1.0, **a)
        k.set_vgm_block(ib, 2, 2, sill=1.0, **b)
        k.set_vgm_block(ib, 1, 2, sill=0.3, **a)
        s1.append(a)
        s2.append(b)
    k.set_search(1, nmax=10)
    k.set_search(2, nmax=10)
    k.solve(nthread=1)
    w = k.get_weights()
    for ib in range(len(grid)):
        np.testing.assert_array_equal(neighbors(w, ib, 0), brute(c1, grid[ib], struct_metric(s1[ib], 2), 10))
        np.testing.assert_array_equal(neighbors(w, ib, 1), brute(c2, grid[ib], struct_metric(s2[ib], 2), 10))


def test_t14_cross_validation():
    rng = np.random.default_rng(15)
    coord = pts2d(rng, 600)
    k = Kriging(ndim=2, cross_validation=True, varying_vgm=True, anisotropic_search=True,
                store_weight=True, seed=1)
    k.set_obs(1, coord, field(coord))
    k.set_grid_cv()
    structs = []
    for ib in range(1, len(coord) + 1):
        s = dict(vtype="sph", sill=1.0, a_major=3000.0, a_minor1=300.0,
                 azimuth=float(rng.uniform(0, 360)))
        k.set_vgm_block(ib, 1, 1, **NUG)
        k.set_vgm_block(ib, 1, 1, **s)
        structs.append(s)
    k.set_search(1, nmax=12)
    k.solve(nthread=1)
    w = k.get_weights()
    for ib in range(len(coord)):
        exp = brute(coord, coord[ib], struct_metric(structs[ib], 2), 13)
        exp = exp[exp != ib]
        got = neighbors(w, ib)
        assert ib not in got
        np.testing.assert_array_equal(got, exp, err_msg=f"block {ib}")


def test_t15_indicator_kriging():
    rng = np.random.default_rng(16)
    coord, grid = pts2d(rng, 2000), pts2d(rng, 60)
    ind = (field(coord) > 10.0).astype(float)
    k = IndicatorKriging(ncat=2, ndim=2, varying_vgm=True, anisotropic_search=True,
                         store_weight=True, seed=1)
    k.set_obs(1, coord, ind)
    k.set_obs(2, coord, 1.0 - ind)
    k.set_grid(grid)
    structs = []
    for ib in range(1, len(grid) + 1):
        az = float(rng.uniform(0, 360))
        a = dict(vtype="sph", a_major=3000.0, a_minor1=300.0, azimuth=az)
        b = dict(vtype="sph", a_major=3000.0, a_minor1=1500.0, azimuth=az + 45.0)
        k.set_vgm_block(ib, 1, 1, sill=0.25, **a)
        k.set_vgm_block(ib, 2, 2, sill=0.25, **b)
        k.set_vgm_block(ib, 1, 2, sill=-0.1, **a)
        structs.append((a, b))
    k.set_search(1, nmax=12)
    k.set_search(2, nmax=12)
    k.solve(nthread=1)
    w = k.get_weights()
    for ib in range(len(grid)):
        for ig in range(2):
            M = struct_metric(structs[ib][ig], 2)
            np.testing.assert_array_equal(neighbors(w, ib, ig), brute(coord, grid[ib], M, 12))


# ---------------------------------------------------------------------------
# T16-T21: choice of structure and settings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nugget", [
    dict(vtype="nug", nugget=0.1, sill=0.0),
    dict(vtype="sph", nugget=0.1, sill=0.0),
])
def test_t16_nugget_first_structure_is_skipped(nugget):
    rng = np.random.default_rng(17)
    coord, grid = pts2d(rng, 3000), pts2d(rng, 60)
    structs = []
    for _ in grid:
        az = float(rng.uniform(0, 360))
        decoy = dict(nugget, a_major=3000.0, a_minor1=300.0, azimuth=az + 90.0)
        structs.append([decoy, dict(vtype="sph", sill=1.0, a_major=3000.0, a_minor1=300.0,
                                    azimuth=az)])
    k = solve_varying(coord, grid, structs, nmax=16)
    check_brute(k, coord, grid, structs, 16)


def test_t17_nugget_only_is_isotropic():
    rng = np.random.default_rng(18)
    coord, grid = pts2d(rng, 2000), pts2d(rng, 40)
    structs = [[dict(vtype="nug", nugget=1.0, sill=0.0, a_major=3000.0, a_minor1=300.0,
                     azimuth=float(rng.uniform(0, 360)))] for _ in grid]
    k = solve_varying(coord, grid, structs, nmax=12)
    w = k.get_weights()
    for ib in range(len(grid)):
        np.testing.assert_array_equal(neighbors(w, ib), brute(coord, grid[ib], np.eye(2), 12))


def test_t18_variograms_read_at_solve_time():
    rng = np.random.default_rng(19)
    coord, grid = pts2d(rng, 3000), pts2d(rng, 50)
    k = Kriging(ndim=2, varying_vgm=True, anisotropic_search=True, store_weight=True, seed=1)
    k.set_obs(1, coord, field(coord))
    k.set_grid(grid)
    k.set_search(1, nmax=12)                       # before any variogram exists
    for rnd in range(2):
        # set_vgm applies to every block; append=False resets them all first
        k.set_vgm(1, 1, "nug", nugget=0.1, sill=0.0, append=(rnd == 0))
        structs = []
        for ib in range(1, len(grid) + 1):
            s = dict(vtype="sph", sill=1.0, a_major=3000.0, a_minor1=300.0,
                     azimuth=float(rng.uniform(0, 360)))
            k.set_vgm_block(ib, 1, 1, **s)
            structs.append([s])
        k.solve(nthread=1)
        check_brute(k, coord, grid, structs, 12)


def test_t19_search_angles_warn_and_are_ignored():
    rng = np.random.default_rng(20)
    coord, grid = pts2d(rng, 2000), pts2d(rng, 40)
    structs = [dict(vtype="sph", sill=1.0, a_major=3000.0, a_minor1=300.0,
                    azimuth=float(rng.uniform(0, 360))) for _ in grid]

    def run(varying, aniso, **angles):
        k = Kriging(ndim=2, varying_vgm=varying, anisotropic_search=aniso,
                    store_weight=True, seed=1)
        k.set_obs(1, coord, field(coord))
        k.set_grid(grid)
        if varying:
            for ib, s in enumerate(structs, 1):
                k.set_vgm_block(ib, 1, 1, **s)
        else:
            k.set_vgm(1, 1, **structs[0])
        k.set_search(1, nmax=12, **angles)
        k.solve(nthread=1)
        return k

    angles = dict(anis1=0.3, azimuth=10.0)
    with pytest.warns(UserWarning, match="ignored"):
        k_ang = run(True, True, **angles)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        k_def = run(True, True)
        run(True, False, **angles)
        run(False, True, **angles)
    np.testing.assert_array_equal(k_ang.get_weights()["inear"], k_def.get_weights()["inear"])
    np.testing.assert_array_equal(k_ang.get_results()[0], k_def.get_results()[0])
    np.testing.assert_array_equal(k_ang.get_results()[1], k_def.get_results()[1])


def test_t20_threads_identical():
    rng = np.random.default_rng(21)
    coord, grid = wells3d(rng, 200, 25), targets3d(rng, 300)
    structs = [[NUG, dict(vtype="sph", sill=1.0, a_major=15000.0, a_minor1=5000.0,
                          a_minor2=30.0, azimuth=float(rng.uniform(0, 360)),
                          dip=float(rng.uniform(0, 3)))] for _ in grid]
    k1 = solve_varying(coord, grid, structs, nmax=16, nthread=1)
    k4 = solve_varying(coord, grid, structs, nmax=16, nthread=4)
    np.testing.assert_array_equal(k1.get_weights()["inear"], k4.get_weights()["inear"])
    np.testing.assert_array_equal(k1.get_results()[0], k4.get_results()[0])
    np.testing.assert_array_equal(k1.get_results()[1], k4.get_results()[1])


def _later_solves():
    """Isotropic, fixed-ellipse and space-time solves (T21)."""
    rng = np.random.default_rng(22)
    coord, grid = pts2d(rng, 1500), pts2d(rng, 50)
    out = {}
    for name, aniso in (("iso", False), ("fixed", True)):
        k = Kriging(ndim=2, anisotropic_search=aniso, store_weight=True, seed=1)
        k.set_obs(1, coord, field(coord))
        k.set_grid(grid)
        k.set_vgm(1, 1, "sph", sill=1.0, a_major=3000.0, a_minor1=1000.0, azimuth=40.0)
        k.set_search(1, nmax=12, anis1=0.2, azimuth=40.0)
        k.solve(nthread=1)
        out[name + "_est"], out[name + "_var"] = (np.array(a) for a in k.get_results())
        out[name + "_inear"] = k.get_weights()["inear"]
    obs = np.column_stack([pts2d(rng, 300, 5000.0), rng.uniform(0, 50, 300),
                           rng.uniform(0, 20, 300)])
    gc = np.column_stack([pts2d(rng, 30, 5000.0), rng.uniform(0, 50, 30)])
    k = SpaceTimeKriging(nvar=1, neglect_error=True, anisotropic_search=True, seed=1)
    k.set_st_model("sum_metric", "linear", at=100.0)
    k.set_obs(ivar=1, coord=obs, value=field(obs[:, :3]))
    k.set_vgm(1, 1, vtype="sph", nugget=0, sill=0.8, a_major=2000, a_minor1=800, a_minor2=40,
              azimuth=20)
    k.set_vgm_temporal(1, 1, vtype="exp", nugget=0, sill=0.5, at_k=10.0)
    k.set_vgm_joint_sills(1, 1, 0.3)
    k.set_grid(gc, rng.uniform(0, 20, 30))
    k.set_search(ivar=1, time_at=100.0, anis1=0.4, anis2=0.02, azimuth=20,
                 sector_search=True, nmax=3)
    k.solve(nthread=1)
    out["st_est"], out["st_var"] = (np.array(a) for a in k.get_results())
    return out


def test_t21_later_solves_not_affected(tmp_path):
    """The thread-private search record must not keep the metric (pitfall 6.1)."""
    rng = np.random.default_rng(23)
    coord, grid = pts2d(rng, 2000), pts2d(rng, 50)
    structs = [[dict(vtype="sph", sill=1.0, a_major=3000.0, a_minor1=150.0,
                     azimuth=float(rng.uniform(0, 360)))] for _ in grid]
    solve_varying(coord, grid, structs, nmax=12, sector=False)
    solve_varying(coord, grid, structs, nmax=4, sector=True)
    got = _later_solves()

    out = tmp_path / "fresh.npz"
    here = os.path.dirname(os.path.abspath(__file__))
    import krigekit
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [os.path.dirname(os.path.dirname(os.path.abspath(krigekit.__file__))), here,
         env.get("PYTHONPATH", "")])
    code = ("import numpy as np, test_varying_anisotropic_search as t; "
            f"np.savez(r'{out}', **t._later_solves())")
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=here)
    ref = np.load(out)
    assert sorted(ref.files) == sorted(got)
    for key in got:
        np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
