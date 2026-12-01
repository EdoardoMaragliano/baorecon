"""BAOReconstructor's independent ``beta``: the solver's RSD parameter.

``bias`` only normalises the density (delta_obs / bias), ``beta`` (default
f / bias) goes to the solver, and ``f`` only enters the line-of-sight term of the
shift. For a sample with purity P (unclustered interlopers) the consistent
choice is bias = b * P, beta = f / b, with the true f in the shift.
"""

import numpy as np
import pytest

from baorecon import reconstruct_positions
from baorecon.reconstruction.bao_reconstructor import BAOReconstructor

F, B, P = 0.8, 1.7, 0.874
NMESH = 32
SOLVERS = ["multigrid", "ifft"]
LOSES = [None, "z"]


@pytest.fixture(scope="module")
def catalogue():
    """Clustered toy catalogue in a box well away from the observer at the origin
    (so the radial line of sight is well defined), randoms covering the data."""
    rng = np.random.default_rng(7)
    lo, L = np.array([1000.0, 1000.0, 1000.0]), 500.0
    k = 2 * np.pi / 125.0
    rand = lo + rng.uniform(0, L, size=(60_000, 3))
    cand = lo + rng.uniform(0, L, size=(60_000, 3))
    x = cand - lo
    w = 1 + 0.6 * np.sin(k * x[:, 0]) * np.cos(k * x[:, 1]) * np.sin(0.7 * k * x[:, 2] + 0.3)
    data = cand[rng.uniform(0, 1.6, size=len(cand)) < w][:20_000]
    return data, rand, lo + L / 2


def _recon(catalogue, solver, los, dtype=np.float64, rectype="rec-sym", **kw):
    data, rand, centre = catalogue
    return BAOReconstructor(
        data_pos=data, random_pos=rand, nmesh=NMESH, boxsize=560.0, boxcentre=centre,
        los=los, R_sm=15.0, pbc=False, RSDspace="RedshiftSpace", rectype=rectype,
        solver_type=solver, device="cpu", dtype=dtype, **kw,
    )


def _los_hat(pos, los):
    """Unit line of sight at each position: radial from the origin, or the axis."""
    if los is None:
        return pos / np.linalg.norm(pos, axis=1, keepdims=True)
    hat = np.zeros_like(pos)
    hat[:, "xyz".index(los)] = 1.0
    return hat


def _rsd_term(psi, pos, los, f):
    n = _los_hat(pos, los)
    return f * np.sum(psi * n, axis=1, keepdims=True) * n


# ----------------------------------------------------------------------------
# a. The default is f / bias: passing it explicitly changes nothing (bitwise)
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("los", LOSES)
@pytest.mark.parametrize("solver", SOLVERS)
def test_explicit_default_beta_is_bitwise_identical(catalogue, solver, los):
    data = catalogue[0]
    default = _recon(catalogue, solver, los, dtype=np.float32, f=F, bias=B)
    explicit = _recon(catalogue, solver, los, dtype=np.float32, f=F, bias=B, beta=F / B)

    np.testing.assert_array_equal(default.interpolate_displacement(data),
                                  explicit.interpolate_displacement(data))
    for a, b in zip(default.run_reconstruction(), explicit.run_reconstruction()):
        np.testing.assert_array_equal(a, b)


# ----------------------------------------------------------------------------
# b. Contaminated sample: old (fP, bP) vs consistent (f, bP, beta=f/b)
# ----------------------------------------------------------------------------
def contamination_deviations(catalogue, solver, los, rectype="rec-sym"):
    """Return (max|Psi_A - Psi_B|, max deviation of x_A - x_B from the expected
    f(1-P)(Psi.n)n for the data, same for the randoms), in Mpc/h."""
    data, rand, _ = catalogue
    rec_a = _recon(catalogue, solver, los, rectype=rectype, f=F * P, bias=B * P)
    rec_b = _recon(catalogue, solver, los, rectype=rectype, f=F, bias=B * P, beta=F / B)

    psi_a, psi_b = rec_a.interpolate_displacement(data), rec_b.interpolate_displacement(data)
    (da, ra), (db, rb) = rec_a.run_reconstruction(), rec_b.run_reconstruction()

    dev_data = np.abs((da - db) - _rsd_term(psi_b, data, los, F * (1 - P))).max()
    if rectype == "rec-sym":
        psi_rand = rec_b.interpolate_displacement(rand)
        dev_rand = np.abs((ra - rb) - _rsd_term(psi_rand, rand, los, F * (1 - P))).max()
    else:   # rec-iso: randoms get no line-of-sight term, so A and B agree
        dev_rand = np.abs(ra - rb).max()
    return np.abs(psi_a - psi_b).max(), dev_data, dev_rand


@pytest.mark.parametrize("rectype", ["rec-sym", "rec-iso"])
@pytest.mark.parametrize("los", LOSES)
@pytest.mark.parametrize("solver", SOLVERS)
def test_contaminated_sample_shift_differs_only_by_the_los_term(catalogue, solver, los, rectype):
    dpsi, dev_data, dev_rand = contamination_deviations(catalogue, solver, los, rectype)
    # float64 run: the two solves see the same density and the same beta up to
    # the rounding of fP/(bP) vs f/b, so everything agrees to ~1e-12 Mpc/h on
    # coordinates of ~1e3 Mpc/h. The tolerance leaves ample room above that and
    # is still ~1e8 times smaller than the f(1-P) Psi term being tested.
    assert dpsi < 1e-9
    assert dev_data < 1e-9
    assert dev_rand < 1e-9


def test_contamination_term_is_not_trivially_small(catalogue):
    """Guard for the test above: the f(1-P)(Psi.n)n term it checks is sizeable."""
    data = catalogue[0]
    rec = _recon(catalogue, "ifft", "z", f=F, bias=B * P, beta=F / B)
    term = _rsd_term(rec.interpolate_displacement(data), data, "z", F * (1 - P))
    assert np.abs(term).max() > 1e-2


# ----------------------------------------------------------------------------
# c. Validation and the property
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [-0.1, np.nan, np.inf])
def test_invalid_beta_is_rejected(catalogue, bad):
    with pytest.raises(ValueError):
        _recon(catalogue, "ifft", "z", f=F, bias=B, beta=bad)


def test_beta_property_and_solver(catalogue):
    default = _recon(catalogue, "ifft", "z", f=F, bias=B)
    assert default.beta == F / B
    given = _recon(catalogue, "ifft", "z", f=F, bias=B, beta=0.3)
    assert given.beta == 0.3
    assert given.f == F and given.bias == B      # beta does not override f
    assert given.solver.beta == 0.3


def test_beta_changes_the_redshift_space_solution(catalogue):
    """beta actually reaches the solver: a different value moves Psi."""
    data = catalogue[0]
    psi_default = _recon(catalogue, "ifft", "z", f=F, bias=B).interpolate_displacement(data)
    psi_zero = _recon(catalogue, "ifft", "z", f=F, bias=B, beta=0.0).interpolate_displacement(data)
    assert np.abs(psi_default - psi_zero).max() > 1e-2


def test_reconstruct_positions_forwards_beta(catalogue):
    data, rand, centre = catalogue
    common = dict(f=F, bias=B * P, nmesh=NMESH, smoothing=15.0, los="z",
                  solver_type="ifft", boxsize=560.0, boxcentre=centre, pbc=False,
                  RSDspace="RedshiftSpace", dtype=np.float64)
    d_api, r_api = reconstruct_positions(data, rand, beta=F / B, **common)
    d_rec, r_rec = _recon(catalogue, "ifft", "z", f=F, bias=B * P, beta=F / B).run_reconstruction()
    np.testing.assert_array_equal(d_api, d_rec)
    np.testing.assert_array_equal(r_api, r_rec)
