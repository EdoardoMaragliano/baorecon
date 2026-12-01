"""BAO reconstruction orchestrator.

Builds the overdensity field, solves for the displacement, and shifts the
data/random catalogues. The compute device, displacement solver class and
line-of-sight strategy are all resolved once in ``__init__``; there is no
``if device == ...`` branching scattered through the methods.
"""

from typing import Optional, Tuple

import numpy as np

from baorecon.field_ops import project_vector_field, shifted_positions_rsd
from baorecon.mesh.los import FixedAxisLOS, LocalLOS
from baorecon.mesh.mesh import Mesh
from baorecon.reconstruction.density import DensityManager
from baorecon.solvers.fft import FFTSolverCPU, FFTSolverGPU
from baorecon.solvers.multigrid import MultigridSolver
from baorecon.utils.formatters import format_positions, format_rectype, format_rsd_space
from baorecon.utils.loggers import setup_logger

logger = setup_logger(__name__)

try:
    import cupy as cp
    from numba import cuda
    CUPY_AVAILABLE = cuda.is_available()
except ImportError:
    CUPY_AVAILABLE = False

_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


class BAOReconstructor:
    """Unified BAO reconstruction orchestrator (FFT or multigrid solver).

    The growth rate, the bias and beta play three independent roles:

    Parameters
    ----------
    f : float
        True growth rate. Used only in the line-of-sight (RSD) term of the
        shift applied to the positions.
    bias : float
        Amplitude of the observed field, ``delta_obs = bias * delta_m``. It only
        normalises the density: the solver receives ``delta_obs / bias``. For a
        sample contaminated by unclustered interlopers (purity ``P``) this is
        the effective bias ``b * P``.
    beta : float, optional
        RSD parameter used by the solver. Defaults to ``f / bias``. Pass it
        explicitly when it differs from that ratio, e.g. ``f / b`` (the true
        bias) for a contaminated sample. Unlike ``pyrecon``'s
        ``set_cosmo(beta=...)``, it does *not* override ``f``. Ignored in real
        space.
    """

    def __init__(
        self,
        data_pos: np.ndarray,
        random_pos: np.ndarray,
        data_weights: Optional[np.ndarray] = None,
        random_weights: Optional[np.ndarray] = None,
        data_ids: Optional[np.ndarray] = None,
        RSDspace: str = "RedshiftSpace",
        nmesh=None,
        boxsize=None,
        boxcentre: Optional[np.ndarray] = None,
        padding: float = 0.01,
        los: Optional[str] = None,
        R_sm: float = 15,
        pbc: bool = False,
        rectype: str = "rec-sym",
        f: float = None,
        bias: float = None,
        MAS: str = "CIC",
        dtype=np.float32,
        threshold_randoms: float = 0.01,
        solver_type: str = "multigrid",
        solver_args: Optional[dict] = None,
        n_iterations: int = 3,
        device: str = "cpu",
        cellsize: Optional[float] = None,
        mas_parallel: bool = False,
        beta: Optional[float] = None,
        **kwargs,
    ) -> None:
        # Nothing below reads **kwargs, so anything landing there would be
        # accepted and silently dropped. Rejecting instead, with a
        # pointer to where the caller probably meant it to go.
        if kwargs:
            unexpected = ", ".join(repr(k) for k in sorted(kwargs))
            hints = []
            if {"smoother", "v_cycles", "n_smooth", "damping"} & set(kwargs):
                hints.append("solver options belong in solver_args={...}")
            if "align_cone" in kwargs:
                hints.append(
                    "align_cone belongs to ReconstructionPipeline: this class "
                    "reconstructs the positions it is given, in the frame it is "
                    "given them in")
            message = f"unexpected keyword argument(s): {unexpected}"
            if hints:
                message += " -- " + "; ".join(hints)
            raise TypeError(message)

        self._padding = padding
        self._dtype = dtype

        # nmesh may be a scalar (cubic) or a per-axis (3,) array. When neither
        # nmesh nor cellsize is given, fall back to the historical 256^3 grid.
        if nmesh is None and cellsize is None:
            raise ValueError("Either nmesh or cellsize MUST be provided!")
        if bias is None:
            raise ValueError("bias must be provided!")
        if f is None:
            raise ValueError("growth rate f must be provided!")
        if beta is not None:
            beta = float(beta)
            if not np.isfinite(beta) or beta < 0:
                raise ValueError(f"beta must be a finite non-negative number, got {beta}")

        # Cast the (often float64) input catalogues to the working precision
        # (float32 by default). This is the single biggest memory saving: the
        # random catalogue is typically 10-50x larger than the data catalogue.
        # Double precision is opt-in via ``dtype`` and propagates from here.
        self.data_pos = format_positions(data_pos, dtype=self._dtype)
        self.random_pos = format_positions(random_pos, dtype=self._dtype)

        # Normalize the LOS string once.
        self._los = None if los is None else str(los).strip().lower()
        if self._los is not None and self._los not in _AXIS_INDEX:
            raise ValueError("los must be None, 'x', 'y' or 'z'")

        self._density_manager = DensityManager(
            data_pos=self.data_pos,
            random_pos=self.random_pos,
            nmesh=nmesh,
            boxsize=boxsize,
            boxcentre=boxcentre,
            padding=self._padding,
            MAS=MAS,
            dtype=dtype,
            data_weights=data_weights,
            random_weights=random_weights,
            pbc=pbc,
            smoothing_radius=R_sm,
            device=device,
            threshold_randoms=threshold_randoms,
            cellsize=cellsize,
            mas_parallel=mas_parallel,
            bias=bias,   # delta_on_mesh is the matter field delta_g / b
        )

        # Read back the resolved geometry (nmesh/boxsize may be derived from cellsize).
        self._nmesh = self._density_manager.nmesh
        self._boxsize = self._density_manager.boxsize
        self._boxcentre = self._density_manager.boxcentre
        self.data_weights = self._density_manager.data_weights
        self.random_weights = self._density_manager.random_weights
        self.MAS = self._density_manager.MAS
        self.mas_parallel = mas_parallel

        if data_ids is not None and len(data_ids) != len(self.data_pos):
            raise ValueError("data_ids length must match data_pos length")
        self.data_ids = data_ids

        self._rectype = format_rectype(rectype)
        self._RSDspace = format_rsd_space(RSDspace)
        self._R_sm = R_sm
        self._pbc = pbc
        self._f = f
        self._bias = bias
        # None means "default to f / bias", resolved on access by the `beta`
        # property (so it follows f and bias rather than freezing their ratio).
        self._beta = beta
        if beta is not None and self._RSDspace == "RealSpace":
            logger.warning("beta=%s is ignored in RealSpace.", beta)
        self._threshold_randoms = threshold_randoms
        self._solver_type = solver_type
        # One bag for solver options, so a caller can reach them either through the
        # dedicated `n_iterations` argument or through `solver_args`. Without this
        # the keyword was accepted (every keyword is -- see the note on **kwargs
        # below) and dropped, leaving the iterative FFT solver pinned at its
        # internal default no matter what the caller or the parfile asked for.
        # An explicit `solver_args` entry wins, being the more specific of the two.
        self._solver_args = dict(solver_args or {})
        self._solver_args.setdefault("n_iterations", int(n_iterations))
        self._device = device

        # --- Resolve device-dependent strategy ONCE ---
        self._los_strategy = self._build_los_strategy()
        self._solver_class = self._select_solver_class()

        self._solver = None

    # ------------------------------------------------------------------
    # One-time strategy resolution
    # ------------------------------------------------------------------
    def _build_los_strategy(self):
        if self._los is None:
            return LocalLOS(
                boxcentre=self._density_manager.boxcentre,
                min_corner=self._density_manager.min_corner,
                boxsize=self._density_manager.boxsize,
                nmesh=self.mesh.nmesh,
                device=self._device,
            )
        return FixedAxisLOS(_AXIS_INDEX[self._los])

    def _select_solver_class(self):
        if self._solver_type == "ifft":
            return FFTSolverGPU if self._device == "gpu" else FFTSolverCPU
        elif self._solver_type == "multigrid":
            return MultigridSolver
        raise ValueError(f"Unknown solver_type: {self._solver_type}")

    # ------------------------------------------------------------------
    # Properties (lazy)
    # ------------------------------------------------------------------
    @property
    def mesh(self) -> Mesh:
        return self._density_manager.mesh

    @property
    def delta_on_mesh(self) -> np.ndarray:
        return self._density_manager.delta_on_mesh

    @property
    def solver(self):
        if self._solver is None:
            logger.debug(f"Initializing {self._solver_type.upper()} solver ({self._device})...")
            # The solvers take the matter field delta_obs / bias (built that way by
            # the density manager) and beta (f / bias unless given); neither f nor
            # the bias reaches them.
            delta = self.delta_on_mesh
            beta = self.beta

            if self._solver_type == "ifft":
                n_iter = self._solver_args.get("n_iterations", 3)
                self._solver = self._solver_class(
                    delta_on_mesh=delta,
                    mesh=self.mesh,
                    los=self._los_strategy,
                    beta=beta,
                    RSDspace=self._RSDspace,
                    n_iterations=n_iter,
                    pbc=self._pbc,
                )
            else:  # multigrid
                # CPU-only solver: a device grid is transferred to the host.
                if CUPY_AVAILABLE and isinstance(delta, cp.ndarray):
                    delta = cp.asnumpy(delta)
                smoother = self._solver_args.get("smoother", "jacobi")
                self._solver = self._solver_class(
                    delta_on_mesh=delta,
                    mesh=self.mesh,
                    los=self._los_strategy,
                    # The multigrid operator applies beta whatever RSDspace is.
                    beta=beta if self._RSDspace == "RedshiftSpace" else 0.0,
                    RSDspace=self._RSDspace,
                    use_plane_parallel=self._los is not None,
                    smoother=smoother,
                    dtype=self._dtype,
                    pbc=self._pbc,
                )
        return self._solver

    @property
    def boxsize(self):
        return self._boxsize

    @property
    def nmesh(self):
        return self._nmesh

    @property
    def cell_size(self):
        return self._boxsize / self._nmesh

    @property
    def boxcentre(self):
        return self._boxcentre

    @property
    def rectype(self):
        return self._rectype

    @property
    def los(self):
        return self._los

    @property
    def R_sm(self):
        return self._R_sm

    @property
    def pbc(self):
        return self._pbc

    @property
    def f(self):
        return self._f

    @property
    def bias(self):
        return self._bias

    @property
    def beta(self):
        """RSD parameter passed to the solver: the given value, or ``f / bias``."""
        return self._f / self._bias if self._beta is None else self._beta

    @property
    def dtype(self):
        return self._dtype

    # ------------------------------------------------------------------
    # Core methods
    # ------------------------------------------------------------------
    def print_info(self):
        logger.info("=" * 60)
        logger.info(f"BAO Reconstruction ({self._solver_type.upper()}) Information:")
        logger.info("=" * 60)
        logger.info(f"Mesh: {self._nmesh}^3 points")
        logger.info(f"Box size: {self._boxsize} Mpc/h")
        logger.info(f"Box centre: {self._boxcentre}")
        logger.info(f"Padding: {self._padding} Mpc/h")
        logger.info(f"Cell size: {np.array2string(np.asarray(self.cell_size), precision=4, separator=', ')} Mpc/h")
        logger.info(f"Line-of-sight: {self._los}")
        logger.info(f"random-density threshold: {self._threshold_randoms}")
        logger.info(f"Smoothing radius: {self._R_sm} Mpc/h")
        logger.info(f"Periodic BC: {self._pbc}")
        logger.info(f"Reconstruction type: {self._rectype}")
        logger.info(f"Mass Assignment Scheme: {self.MAS}")
        logger.info(f"RSD Space: {self._RSDspace}")
        logger.info(f"Growth rate f: {self._f}")
        logger.info(f"Bias: {self._bias}")
        beta_src = "f/bias" if self._beta is None else "given"
        logger.info(f"Beta (solver): {self.beta} ({beta_src})")
        logger.info(f"Data points: {len(self.data_pos)}")
        logger.info(f"Random points: {len(self.random_pos)}")
        logger.info(f"mas parallel is: {self.mas_parallel}")
        logger.info(f"solver args {self._solver_args}")
        logger.info("=" * 60)

    def interpolate_displacement(self, positions: np.ndarray, survey_frame: bool = True) -> np.ndarray:
        """Real-space displacement field Psi at the tracer positions.

        Reads the solved displacement out of the active solver at ``positions``
        (interpolating the spectral Psi grid for FFT, differentiating the
        potential on the fly for multigrid) and returns a host ``(N, 3)`` array.
        No redshift-space term is added here; see :meth:`get_rsd_displacement`.

        Parameters
        ----------
        positions : np.ndarray
            Tracer positions, shape ``(N, 3)``.
        survey_frame : bool, default True
            If True the positions are in the survey frame and the read-out
            kernel maps each one to the box frame as it reads it (no box-frame
            copy is built); if False they are already box-frame.

        Returns
        -------
        np.ndarray
            The displacement ``Psi(positions)``, shape ``(N, 3)``.
        """
        # Every solver reads the displacement out through the same interface and
        # returns a host (N, 3) array; the FFT/multigrid difference (interpolate a
        # spectral Psi grid vs. differentiate the potential on the fly) is hidden
        # behind read_displacement_at.
        return self.solver.read_displacement_at(positions, mas=self.MAS, survey_frame=survey_frame)

    def get_rsd_displacement(self, tracer_psi: np.ndarray, tracer_pos: np.ndarray) -> np.ndarray:
        """Redshift-space distortion (RSD) contribution to the displacement.

        Projects the real-space displacement ``tracer_psi`` onto the line of
        sight and scales it by the growth rate ``f``, giving the extra
        ``f * (Psi . n_hat) n_hat`` term that must be added to the real-space
        displacement in redshift space. The line of sight is per-tracer radial
        (local LOS) or a fixed axis (plane-parallel), matching the reconstructor
        configuration. Returns zeros when ``RSDspace`` is ``'RealSpace'``.

        Parameters
        ----------
        tracer_psi : np.ndarray
            Real-space displacement at the tracers, shape ``(N, 3)``, as returned
            by :meth:`interpolate_displacement`.
        tracer_pos : np.ndarray
            Tracer positions in the survey frame, shape ``(N, 3)`` (used to build
            the local line of sight).

        Returns
        -------
        np.ndarray
            The RSD displacement contribution, shape ``(N, 3)``.
        """
        if self._RSDspace == "RealSpace":
            logger.warning("RSD displacement requested but RSDspace is 'RealSpace'. Returning zeros.")
            return np.zeros_like(tracer_psi)

        if self._los is None:
            # Local line-of-sight in the original survey frame.
            norm = np.linalg.norm(tracer_pos, axis=1, keepdims=True)
            mask = norm[:, 0] > 0
            tracers_los = np.zeros_like(tracer_pos)
            np.divide(tracer_pos, norm, out=tracers_los, where=norm > 0)
            logger.debug("Using local line-of-sight for RSD displacement")
            psi_parallel = project_vector_field(tracer_psi, tracers_los)
            psi_parallel *= self._f
        else:
            # Fixed plane-parallel line-of-sight (same for all tracers).
            direction = self._los_strategy.direction
            psi_parallel = (tracer_psi @ direction).reshape(-1, 1) * direction
            psi_parallel *= self._f
        return psi_parallel

    def _shifted_positions(self, tracer_psi: np.ndarray, tracer_pos: np.ndarray,
                           with_rsd: bool) -> np.ndarray:
        """``tracer_pos - (tracer_psi + RSD term)`` in the survey frame, one fused pass.

        The RSD term is ``f (Psi . n) n`` with the configured line of sight
        (radial or fixed axis); ``with_rsd=False`` drops it (real space, or the
        randoms of rec-iso). Same formula as :meth:`get_rsd_displacement`, which
        stays as the public numpy reference; the two agree to rounding.
        """
        radial = self._los is None
        los = (np.zeros(3, dtype=tracer_pos.dtype) if radial
               else np.asarray(self._los_strategy.direction, dtype=tracer_pos.dtype))
        f = float(self._f) if with_rsd else 0.0
        out = np.empty_like(tracer_pos)
        return shifted_positions_rsd(tracer_pos, tracer_psi, f, radial, los, out)

    def _shift_gals(self) -> np.ndarray:
        # Psi is read straight at the survey-frame positions (the kernel moves
        # them to the box frame as it reads them); the shift itself happens in
        # the survey frame too.
        logger.info(f"Computing displacement for galaxies ({self._RSDspace})...")
        tracer_psi = self.interpolate_displacement(self.data_pos, survey_frame=True)
        return self._shifted_positions(tracer_psi, self.data_pos,
                                       with_rsd=self._RSDspace == "RedshiftSpace")

    def _shift_randoms(self) -> np.ndarray:
        # rec-sym moves the randoms like the galaxies; rec-iso leaves out the
        # RSD term so the randoms are shifted in real space only.
        logger.info(f"Computing displacement for randoms ({self._rectype}, {self._RSDspace})...")
        tracer_psi = self.interpolate_displacement(self.random_pos, survey_frame=True)
        with_rsd = self._rectype == "rec-sym" and self._RSDspace == "RedshiftSpace"
        return self._shifted_positions(tracer_psi, self.random_pos, with_rsd=with_rsd)

    def run_reconstruction(self) -> Tuple[np.ndarray, np.ndarray]:
        logger.info(f"Starting BAO reconstruction ({self._solver_type.upper()})...")
        logger.info(f"Reconstruction type: {self._rectype}, RSD space: {self._RSDspace}")
        self.print_info()

        # Trigger the solve explicitly so that it is logged here and not inside the
        # first read-out. The multigrid read-out differentiates the potential at the
        # tracer positions, so only phi is needed; the FFT solvers read Psi from the
        # (nx, ny, nz, 3) displacement mesh.
        if self._solver_type == "multigrid":
            _ = self.solver.potential
        else:
            _ = self.solver.displacement

        logger.info("Shifting galaxies...")
        data_pos_rec = self._shift_gals()
        logger.info("Shifting randoms...")
        random_pos_rec = self._shift_randoms()

        if self._pbc:
            min_corner = self._density_manager.min_corner
            data_pos_rec = (np.mod(data_pos_rec - min_corner, self._boxsize) + min_corner)
            random_pos_rec = (np.mod(random_pos_rec - min_corner, self._boxsize) + min_corner)

        logger.info("BAO reconstruction completed successfully")
        return data_pos_rec, random_pos_rec
