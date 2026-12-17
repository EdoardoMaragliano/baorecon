"""Convergence control of the multigrid solve: residual reporting and ``tol``.

Without ``tol`` the solve keeps its fixed V-cycle schedule (results unchanged)
and only reports the final relative residual. With ``tol`` the fine level
cycles until the residual is at most ``tol``, and stops with a warning when it
stagnates or runs out of ``max_cycles``. The residual is measured with the mean
removed (the periodic operator annihilates constants), so a source with a
non-zero mean, as Jacobi receives it, can still converge.
"""

import numpy as np
import pytest

from baorecon.mesh.los import FixedAxisLOS
from baorecon.mesh.mesh import Mesh
from baorecon.solvers.multigrid._kernels import demeaned_sumsq_jit, residual_jit
from baorecon.solvers.multigrid.solver import MultigridSolver, _RawMultigrid

BOX = 1000.0
N = 32
BC_PP = np.full(3, BOX / 2)
BC_RADIAL = np.full(3, 1.5 * BOX)


def _source(n=N, seed=0, mean=0.0, dtype=np.float64):
    """Gaussian-smoothed white noise (all scales), with the requested mean."""
    w = np.random.default_rng(seed).standard_normal((n, n, n))
    k = 2.0 * np.pi * np.fft.fftfreq(n)
    kz = 2.0 * np.pi * np.fft.rfftfreq(n)
    k2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2
    src = np.fft.irfftn(np.fft.rfftn(w) * np.exp(-k2), s=w.shape)
    return (src - src.mean() + mean).astype(dtype)


def _solver(delta, smoother="jacobi", plane_parallel=True, beta=0.4, **kwargs):
    centre = BC_PP if plane_parallel else BC_RADIAL
    mesh = Mesh(nmesh=delta.shape[0], boxsize=BOX, boxcentre=centre)
    return MultigridSolver(delta, mesh, beta=beta, los=FixedAxisLOS(2) if plane_parallel else None,
                           RSDspace="RedshiftSpace", use_plane_parallel=plane_parallel,
                           dtype=delta.dtype, smoother=smoother, **kwargs)


def _independent_residual(phi, delta, plane_parallel=True, beta=0.4):
    """||r - mean r|| / ||f - mean f||, computed with plain numpy."""
    centre = BC_PP if plane_parallel else BC_RADIAL
    dims = np.asarray(delta.shape, dtype=np.int32)
    out = np.zeros(delta.size, dtype=delta.dtype)
    residual_jit(phi.ravel().astype(delta.dtype), delta.ravel(), out, dims, int(dims[0]), 0,
                 np.full(3, BOX, delta.dtype), centre.astype(delta.dtype), beta,
                 np.array([0.0, 0.0, 1.0], delta.dtype), plane_parallel)
    f = delta.ravel().astype(np.float64)
    r = out.astype(np.float64)
    return np.linalg.norm(r - r.mean()) / np.linalg.norm(f - f.mean())


def test_demeaned_sumsq_matches_numpy():
    x = np.random.default_rng(1).standard_normal(10_000) + 3.0
    expected = np.sum((x - x.mean()) ** 2)
    assert demeaned_sumsq_jit(x) == pytest.approx(expected, rel=1e-10)


def test_demeaned_sumsq_when_the_mean_dominates():
    """Regression: a one-pass sum(x^2) - sum(x)^2/n returned 0 here (the Jacobi
    residual of a source with non-zero mean is a large constant plus a tiny rest)."""
    rest = 1e-11 * np.random.default_rng(2).standard_normal(1_000_000)
    x = 6e-4 + rest - rest.mean()
    assert demeaned_sumsq_jit(x) == pytest.approx(np.sum((rest - rest.mean()) ** 2), rel=1e-6, abs=0)


@pytest.mark.parametrize("smoother", ["jacobi", "mcgs"])
def test_fixed_schedule_is_unchanged_and_reports_its_residual(smoother):
    """Without tol: same potential as the raw fixed-schedule FMG, one residual reported."""
    delta = _source(mean=0.0)
    s = _solver(delta, smoother)
    phi = s.potential
    v_cycles, n_smooth = MultigridSolver._FMG_DEFAULTS[smoother]
    raw = _RawMultigrid(N_fine=np.array(delta.shape, np.int32), boxsize=np.full(3, BOX),
                        boxcenter=BC_PP, use_plane_parallel=True, dtype=delta.dtype,
                        smoother=smoother)
    ref = raw.solve_fmg(delta, beta=0.4, los=np.array([0.0, 0.0, 1.0]),
                        v_cycles=v_cycles, n_smooth=n_smooth, damping=0.4)
    np.testing.assert_array_equal(phi, ref)
    assert s.converged is None
    assert len(s.residual_history) == 1
    assert s.residual == pytest.approx(_independent_residual(phi, delta), rel=1e-6)


@pytest.mark.parametrize("smoother", ["jacobi", "mcgs"])
def test_tol_is_reached(smoother):
    delta = _source()
    s = _solver(delta, smoother, tol=1e-8)
    phi = s.potential
    assert s.converged is True
    assert s.residual <= 1e-8
    assert _independent_residual(phi, delta) <= 1e-8 * 1.001
    # the history decreases monotonically to the reported residual
    h = np.asarray(s.residual_history)
    assert np.all(np.diff(h) < 0) and h[-1] == s.residual


def test_tol_converges_on_a_source_with_nonzero_mean():
    """Jacobi gets the painted overdensity with its mean: the demeaned residual still converges."""
    s = _solver(_source(mean=0.05), "jacobi", tol=1e-7)
    s.potential
    assert s.converged is True


def test_loose_tol_needs_fewer_cycles_than_tight():
    delta = _source()
    loose = _solver(delta, "mcgs", tol=1e-3)
    tight = _solver(delta, "mcgs", tol=1e-9)
    loose.potential, tight.potential
    assert len(loose.residual_history) < len(tight.residual_history)


def test_max_cycles_warns_and_reports_not_converged():
    s = _solver(_source(), "jacobi", tol=1e-14, max_cycles=1)
    with pytest.warns(UserWarning, match="did not reach tol"):
        s.potential
    assert s.converged is False
    assert len(s.residual_history) == 1


def test_stagnation_is_detected_and_warned():
    """Below the float64 rounding floor (~1e-14) the residual cannot go: an
    unreachable tol stops there, not at max_cycles."""
    s = _solver(_source(), "mcgs", tol=1e-18, max_cycles=200)
    with pytest.warns(UserWarning, match="stagnated"):
        s.potential
    assert s.converged is False
    assert len(s.residual_history) < 200


@pytest.mark.parametrize("smoother", ["jacobi", "mcgs"])
def test_radial_converges_to_the_same_solution_for_both_smoothers(smoother):
    """Radial line of sight, beta > 0: the operator is not symmetric, so the
    solvable source is f minus a *weighted* mean. mcgs used to stall at ~1e-5
    after subtracting the plain mean; with the per-cycle residual-mean
    correction it converges, and to the solution Jacobi reaches on its own."""
    delta = _source(mean=0.05)
    s = _solver(delta, smoother, plane_parallel=False, tol=1e-11, max_cycles=60)
    psi = s.displacement
    assert s.converged is True
    ref = _solver(delta, "jacobi", plane_parallel=False, tol=1e-11, max_cycles=60).displacement
    rel = np.sqrt(((psi - ref) ** 2).sum(-1).mean() / (ref ** 2).sum(-1).mean())
    assert rel < 1e-9, rel


def test_radial_mcgs_removes_more_than_the_plain_mean():
    """The constant mcgs removes is the weighted mean, not the arithmetic one,
    and the caller's source is left untouched."""
    delta = _source(mean=0.05)
    before = delta.copy()
    raw = _RawMultigrid(N_fine=np.array(delta.shape, np.int32), boxsize=np.full(3, BOX),
                        boxcenter=BC_RADIAL, use_plane_parallel=False, dtype=delta.dtype,
                        smoother="mcgs")
    raw.solve_fmg(delta, beta=0.4, los=np.zeros(3), v_cycles=4, n_smooth=3, tol=1e-11)
    np.testing.assert_array_equal(delta, before)
    assert raw.converged is True
    assert raw.removed_constant != pytest.approx(delta.mean(), rel=1e-9, abs=0)


def test_unknown_option_is_rejected():
    with pytest.raises(TypeError, match="unexpected multigrid option"):
        _solver(_source(), "jacobi", v_cycle=3)


def test_invalid_tol_is_rejected():
    s = _solver(_source(), "jacobi", tol=0.0)
    with pytest.raises(ValueError, match="tol > 0"):
        s.potential


def test_reconstructor_forwards_solver_options():
    """v_cycles/tol given in solver_args reach the multigrid (they used to be dropped)."""
    from baorecon.reconstruction.bao_reconstructor import BAOReconstructor

    rng = np.random.default_rng(4)
    data = rng.uniform(100, 900, size=(3000, 3))
    rand = rng.uniform(100, 900, size=(9000, 3))
    common = dict(data_pos=data, random_pos=rand, RSDspace="RedshiftSpace", nmesh=N,
                  boxsize=BOX, boxcentre=BC_PP, padding=0.0, los="z", R_sm=15.0,
                  pbc=False, f=0.8, bias=2.0, dtype=np.float64, solver_type="multigrid")

    one = BAOReconstructor(solver_args={"v_cycles": 1}, **common).solver
    default = BAOReconstructor(**common).solver
    one.potential, default.potential
    assert one.residual > 10 * default.residual

    tight = BAOReconstructor(solver_args={"smoother": "mcgs", "tol": 1e-8}, **common).solver
    tight.potential
    assert tight.converged is True and tight.residual <= 1e-8

    with pytest.raises(TypeError, match="unexpected multigrid option"):
        BAOReconstructor(solver_args={"v_cycle": 3}, **common).solver
