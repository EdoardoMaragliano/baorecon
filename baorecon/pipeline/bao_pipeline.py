"""End-to-end BAO reconstruction pipeline driven by a YAML or INI configuration."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import pickle

import numpy as np
from astropy.io import fits

from baorecon.pipeline._cone import build_frame, rotate_all, unrotate_all
from baorecon.reconstruction.bao_reconstructor import BAOReconstructor
from baorecon.utils.frames import ConeFrame
from baorecon.io.catalog_io import Catalog
from baorecon.io.config import CatalogConfig, resolve_coordinate_input
from baorecon.io.naming import NamingTokenizer
from baorecon.utils.coordinates import create_cosmology, radec_z_to_xyz, xyz_to_radec_z
from baorecon.utils.formatters import format_positions
from baorecon.utils.loggers import setup_logger

logger = setup_logger(__name__)


def _coerce_nmesh(value):
    """Coerce a YAML ``nmesh`` entry to None, an int, or a list of three ints.

    Accepts a scalar (cubic grid) or a length-3 list/tuple (anisotropic grid);
    validation/broadcasting happens downstream in ``format_nmesh``.
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return [int(v) for v in value]
    return int(value)


def _to_host(array):
    """Return a host (NumPy) copy of ``array``, converting from CuPy if needed.

    On the GPU path the solver fields (notably the displacement grid) are CuPy
    arrays, which ``astropy.io.fits`` and the rest of the I/O layer cannot
    consume directly. NumPy inputs (and ``None``) are returned untouched.
    """
    if array is None:
        return None
    try:
        import cupy as cp

        if isinstance(array, cp.ndarray):
            return cp.asnumpy(array)
    except ImportError:
        pass
    return np.asarray(array)


class ReconstructionPipeline:
    """High-level orchestrator that runs catalog I/O and BAO reconstruction."""

    def __init__(self, config_file: str) -> None:
        self.config_file = config_file
        # YAML or INI, chosen by extension.
        self.config = CatalogConfig.from_file(config_file)
        self.catalog = Catalog(self.config)
        self.cosmology = create_cosmology(**self.config.cosmology)

        # Multi-GPU: under `mpirun -np P` with device='gpu' each rank binds one
        # GPU and owns an x-slab of the mesh; every rank runs the same pipeline
        # code (catalogues and geometry are replicated, grids are distributed)
        # and only rank 0 writes outputs. Serial otherwise -- single-process
        # runs are completely unaffected.
        from baorecon.utils.distributed import DistEnv, auto_dist_env

        if self.config.reconstruction.get("device", "cpu") == "gpu":
            self.dist_env = auto_dist_env()
        else:
            self.dist_env = DistEnv.serial()

        # Single source of truth for the working precision (default float32).
        # Coordinate arrays are cast to this and it is forwarded to the
        # reconstructor: the coordinate helpers now preserve their input dtype,
        # so the pipeline must own the cast rather than relying on them.
        self.dtype = np.dtype(self.config.reconstruction.get("dtype", "float32")).type

        # Optional cone alignment: rotate the catalogue so the survey's mean line
        # of sight lies along z, which tightens the bounding box. Off by default,
        # so existing runs are unchanged; the frame is built in convert_to_xyz.
        self.align_cone = bool(self.config.reconstruction.get("align_cone", False))
        self.cone_frame: Optional[ConeFrame] = None

        self.data_pos_ra: Optional[np.ndarray] = None
        self.data_pos_dec: Optional[np.ndarray] = None
        self.data_pos_z: Optional[np.ndarray] = None
        self.random_pos_ra: Optional[np.ndarray] = None
        self.random_pos_dec: Optional[np.ndarray] = None
        self.random_pos_z: Optional[np.ndarray] = None
        self.data_pos_xyz: Optional[np.ndarray] = None
        self.random_pos_xyz: Optional[np.ndarray] = None
        self.data_weights: Optional[np.ndarray] = None
        self.random_weights: Optional[np.ndarray] = None
        self.data_ids: Optional[np.ndarray] = None
        self.random_ids: Optional[np.ndarray] = None
        self.reconstructor: Optional[BAOReconstructor] = None
        self.data_rec_xyz: Optional[np.ndarray] = None
        self.random_rec_xyz: Optional[np.ndarray] = None
        self.data_rec_ra: Optional[np.ndarray] = None
        self.data_rec_dec: Optional[np.ndarray] = None
        self.random_rec_ra: Optional[np.ndarray] = None
        self.random_rec_dec: Optional[np.ndarray] = None
        self.data_rec_z: Optional[np.ndarray] = None
        self.random_rec_z: Optional[np.ndarray] = None

    def load_catalogs(self) -> None:
        """Load input FITS catalogs and extract raw arrays."""
        self.catalog.load()
        (
            self.data_pos_ra,
            self.data_pos_dec, 
            self.data_pos_z,
            self.data_weights,
            self.data_ids,
            self.random_pos_ra, 
            self.random_pos_dec, 
            self.random_pos_z,
            self.random_weights,
            self.random_ids,
        ) = self.catalog.get_positions_weights_ids(target_dtype=self.dtype)

    def convert_to_xyz(self) -> Tuple[np.ndarray, np.ndarray]:
        """Put the catalogue positions into Cartesian form for the reconstructor.

        With ``coordinate_system.input = "ra_dec_z"`` (the default) the observed
        RA/DEC/redshift columns are converted through the configured cosmology.
        With ``"cartesian"`` the columns already are x/y/z and are only stacked:
        no cosmology, no angular units, no distance units are involved.
        """
        if self.data_pos_ra is None or self.random_pos_ra is None:
            self.load_catalogs()

        coordinate_cfg = self.config.coordinate_system
        if resolve_coordinate_input(coordinate_cfg) == "cartesian":
            # The catalogue columns already are x/y/z: stack them and skip the
            # conversion entirely. No cosmology is involved on this path.
            logger.info("Input coordinates are Cartesian; skipping the sky conversion.")
            self.data_pos_xyz = format_positions(
                np.column_stack((self.data_pos_ra, self.data_pos_dec, self.data_pos_z)),
                dtype=self.dtype)
            self.random_pos_xyz = format_positions(
                np.column_stack((self.random_pos_ra, self.random_pos_dec, self.random_pos_z)),
                dtype=self.dtype)
            if self.align_cone:
                # No angles on this path -- the axis comes from the random positions.
                self.cone_frame = build_frame(self.dtype, positions=self.random_pos_xyz)
                rotate_all(self.cone_frame, self.data_pos_xyz, self.random_pos_xyz)
            self.data_pos_ra = self.data_pos_dec = self.data_pos_z = None
            self.random_pos_ra = self.random_pos_dec = self.random_pos_z = None
            return self.data_pos_xyz, self.random_pos_xyz

        ra_dec_unit = coordinate_cfg.get("ra_dec_unit", "deg")
        distance_unit = coordinate_cfg.get("distance_unit", "Mpc/h")

        data_xyz, _ = radec_z_to_xyz(
            self.data_pos_ra,
            self.data_pos_dec,
            self.data_pos_z,
            cosmo=self.cosmology,
            ra_dec_unit=ra_dec_unit,
            distance_unit=distance_unit,
        )
        random_xyz, _ = radec_z_to_xyz(
            self.random_pos_ra,
            self.random_pos_dec,
            self.random_pos_z,
            cosmo=self.cosmology,
            ra_dec_unit=ra_dec_unit,
            distance_unit=distance_unit,
        )
        # Positions are already loaded at the working precision (self.dtype) and
        # coordinates.py preserves it, so format_positions just validates shape.
        # Build the cone frame while the angles are still alive: they are dropped
        # just below, and from_angles is the cheaper route anyway.
        if self.align_cone:
            self.cone_frame = build_frame(
                self.dtype, ra=self.random_pos_ra, dec=self.random_pos_dec)

        # Drop the raw RA/DEC/z now -- only needed to build the xyz arrays (the
        # random catalogue is the large one).
        self.data_pos_ra = self.data_pos_dec = self.data_pos_z = None
        self.random_pos_ra = self.random_pos_dec = self.random_pos_z = None

        self.data_pos_xyz = format_positions(data_xyz, dtype=self.dtype)
        self.random_pos_xyz = format_positions(random_xyz, dtype=self.dtype)
        if self.cone_frame is not None:
            rotate_all(self.cone_frame, self.data_pos_xyz, self.random_pos_xyz)
        return self.data_pos_xyz, self.random_pos_xyz


    def build_reconstructor(self) -> BAOReconstructor:
        """Instantiate the BAO reconstructor using the configuration values."""
        if self.data_pos_xyz is None or self.random_pos_xyz is None:
            self.convert_to_xyz()

        reconstruction_cfg = self.config.reconstruction

        # Grid resolution: `cellsize` (target cell size) is mutually exclusive
        # with `nmesh`/`boxsize`. When `cellsize` is given, leave `nmesh` unset
        # so it is derived per axis from the catalogue extent; otherwise fall
        # back to the historical 256^3 default.
        cellsize = reconstruction_cfg.get("cellsize")
        if cellsize is not None:
            cellsize = float(cellsize)
        nmesh_cfg = reconstruction_cfg.get("nmesh")
        if cellsize is None and nmesh_cfg is None:
            nmesh_cfg = 256

        self.reconstructor = BAOReconstructor(
            data_pos=self.data_pos_xyz,
            random_pos=self.random_pos_xyz,
            data_weights=self.data_weights,
            random_weights=self.random_weights,
            data_ids=self.data_ids,
            RSDspace=reconstruction_cfg.get("RSDspace", "RealSpace"),
            nmesh=_coerce_nmesh(nmesh_cfg),
            boxsize=reconstruction_cfg.get("boxsize"),
            boxcentre=reconstruction_cfg.get("boxcentre"),
            padding=float(reconstruction_cfg.get("padding", 0.0)),
            los=reconstruction_cfg.get("los", "z"),
            R_sm=float(reconstruction_cfg.get("R_sm", 15.0)),
            pbc=bool(reconstruction_cfg.get("pbc", True)),
            rectype=reconstruction_cfg.get("rectype", "rec-sym"),
            f=float(reconstruction_cfg.get("f", 0.88)),
            bias=float(reconstruction_cfg.get("bias", 1.0)),
            beta=None if reconstruction_cfg.get("beta") is None else float(reconstruction_cfg["beta"]),
            MAS=reconstruction_cfg.get("MAS", "CIC"),
            dtype=self.dtype,
            threshold_randoms=float(reconstruction_cfg.get("threshold_randoms", 0.7)),
            solver_type=reconstruction_cfg.get("solver_type", "ifft"),
            n_iterations=int(reconstruction_cfg.get("n_iterations", 3)),
            device=reconstruction_cfg.get("device", "cpu"),
            cellsize=cellsize,
            dist=self.dist_env,
        )
        return self.reconstructor

    def reconstruct(self) -> Tuple[np.ndarray, np.ndarray]:
        """Run the BAO reconstruction and keep the reconstructed XYZ positions."""
        if self.reconstructor is None:
            self.build_reconstructor()

        assert self.reconstructor is not None
        self.data_rec_xyz, self.random_rec_xyz = self.reconstructor.run_reconstruction()
        return self.data_rec_xyz, self.random_rec_xyz

    def convert_back(self) -> Tuple[np.ndarray, ...]:
        """Return the reconstructed positions in the run's input coordinate system.

        For ``ra_dec_z`` input the reconstructed XYZ is converted back to
        RA/DEC/redshift. For ``cartesian`` input there is nothing to convert:
        the reconstructed positions are already the output.

        The three components are kept as separate 1D arrays (not stacked into an
        (N, 2)), so the large random catalogue avoids an extra full-size copy.
        """
        if self.data_rec_xyz is None or self.random_rec_xyz is None:
            self.reconstruct()

        if self.cone_frame is not None:
            # Back to the survey frame before anything reads these as sky
            # positions. The pre-reconstruction arrays go too while they are
            # still alive: _save_catalogs forms the tracer displacements as
            # ``pos_xyz - rec_xyz``, which would otherwise straddle two frames.
            unrotate_all(self.cone_frame, self.data_rec_xyz, self.random_rec_xyz,
                         self.data_pos_xyz, self.random_pos_xyz)

        coordinate_cfg = self.config.coordinate_system
        if resolve_coordinate_input(coordinate_cfg) == "cartesian":
            # Cartesian in, Cartesian out: the reconstructed positions are already
            # the output. Converting them to the sky would invent RA/DEC/z from a
            # box through a cosmology that never entered the run. These are views
            # on the (N, 3) arrays, so nothing is copied; the write-out path puts
            # them back into the configured coord1/coord2/coord3 columns.
            logger.info("Input coordinates were Cartesian; no back-conversion needed.")
            (self.data_rec_ra, self.data_rec_dec, self.data_rec_z) = (
                self.data_rec_xyz[:, 0], self.data_rec_xyz[:, 1], self.data_rec_xyz[:, 2])
            (self.random_rec_ra, self.random_rec_dec, self.random_rec_z) = (
                self.random_rec_xyz[:, 0], self.random_rec_xyz[:, 1], self.random_rec_xyz[:, 2])
            return (
                self.data_rec_ra, self.data_rec_dec, self.data_rec_z,
                self.random_rec_ra, self.random_rec_dec, self.random_rec_z,
            )

        logger.info("Converting back to RA/DEC/redshift...")
        ra_dec_unit = coordinate_cfg.get("ra_dec_unit", "deg")
        distance_unit = coordinate_cfg.get("distance_unit", "Mpc/h")

        self.data_rec_ra, self.data_rec_dec, self.data_rec_z, _ = xyz_to_radec_z(
            self.data_rec_xyz,
            cosmo=self.cosmology,
            ra_dec_unit=ra_dec_unit,
            distance_unit=distance_unit,
        )

        self.random_rec_ra, self.random_rec_dec, self.random_rec_z, _ = xyz_to_radec_z(
            self.random_rec_xyz,
            cosmo=self.cosmology,
            ra_dec_unit=ra_dec_unit,
            distance_unit=distance_unit,
        )

        logger.info("Conversion complete.")
        return (
            self.data_rec_ra, self.data_rec_dec, self.data_rec_z,
            self.random_rec_ra, self.random_rec_dec, self.random_rec_z,
        )

    def apply_mask(self, data_mask: Optional[np.ndarray] = None, random_mask: Optional[np.ndarray] = None) -> None:
        """Apply boolean masks while keeping IDs aligned to the filtered catalogues."""
        if data_mask is not None:
            self.catalog.apply_mask(np.asarray(data_mask, dtype=bool), is_data=True)
        if random_mask is not None:
            self.catalog.apply_mask(np.asarray(random_mask, dtype=bool), is_data=False)

    def _prepare_output(self) -> Tuple[Path, str, set]:
        """Resolve the output folder, base filename, and requested save options."""
        output_cfg = self.config.output
        save_options = set(output_cfg.get("save", ["catalogs"]))
        output_folder = Path(output_cfg.get("folder", "."))
        output_folder.mkdir(parents=True, exist_ok=True)

        pattern = output_cfg.get("naming_pattern", "rec_{name}_{solver}")
        base_name = NamingTokenizer.format_name(
            pattern,
            name=self.config.catalog_name or "catalog",
            solver=self.config.reconstruction.get("solver_type", "ifft"),
            nmesh=self.config.reconstruction.get("nmesh", 256),
            boxsize=self.config.reconstruction.get("boxsize", "auto"),
            z0=self.config.reconstruction.get("redshift", 1.0),
            H0=self.config.cosmology.get("H0", 67.11),
            Om0=self.config.cosmology.get("Om0", 0.3175),
        )
        return output_folder, base_name, save_options

    def _save_grids(self, output_folder: Path, base_name: str, save_options: set) -> Dict[str, str]:
        """Save the density/potential/displacement grids and the pickled reconstructor.

        Each grid is copied to host, written, and its host copy released before
        the next (larger) grid is converted -- so the density, potential, and
        displacement host copies are never held at once. On the GPU path the
        device grid is also dropped once it is on disk (freeing the pool), so
        e.g. the device potential is gone before the 3x-larger displacement
        host copy is made. All drops are skipped when ``reconstructor_object``
        is requested, since the pickle serialises the reconstructor with its
        grids intact.
        """
        saved_paths: Dict[str, str] = {}
        solver = self.reconstructor.solver if self.reconstructor is not None else None
        density_manager = (
            getattr(self.reconstructor, "_density_manager", None) if self.reconstructor is not None else None
        )
        keep_grids = "reconstructor_object" in save_options
        on_gpu = self.config.reconstruction.get("device", "cpu") == "gpu"

        def _save_fits_image(data: np.ndarray, suffix: str) -> str:
            path = str(output_folder / (base_name + suffix))
            host = _to_host(data)  # device -> host copy on the GPU path
            if self.dist_env.is_distributed:
                # Collective: every rank contributes its x-slab; rank 0 writes.
                host = self.dist_env.gather_x_slabs(host)
                if host is None:
                    return path
            fits.writeto(path, host, overwrite=True, output_verify="silentfix")
            del host  # release the host copy before the next grid is converted
            logger.info("Saved FITS image to {0}".format(path))
            return path

        def _drop_device_grid(obj, attr: str, still_needed: bool = False) -> None:
            """Drop ``obj``'s reference to a saved grid and reclaim its memory."""
            if keep_grids or still_needed or obj is None:
                return
            setattr(obj, attr, None)
            if on_gpu:
                try:
                    import cupy as cp

                    cp.get_default_memory_pool().free_all_blocks()
                except ImportError:
                    pass

        if "grid_density" in save_options:
            assert density_manager is not None
            density = density_manager.delta_on_mesh
            if density is not None:
                saved_paths["grid_density"] = _save_fits_image(density, "_density.fits")
            else:
                logger.warning("Density not computed or available. Skipping save.")
            del density
            _drop_device_grid(density_manager, "_delta_on_mesh")

        if "grid_potential" in save_options:
            assert solver is not None
            potential = solver.potential
            if potential is not None:
                saved_paths["grid_potential"] = _save_fits_image(potential, "_potential.fits")
            else:
                logger.warning("Potential not computed or available in solver. Skipping save.")
            del potential
            # The potential is only still needed if a displacement save is pending
            # and the displacement has not been computed yet.
            still_needed = (
                "grid_displacement" in save_options
                and getattr(solver, "_displacement", None) is None
            )
            _drop_device_grid(solver, "_potential", still_needed=still_needed)

        if "grid_displacement" in save_options:
            assert solver is not None
            displacement = solver.displacement
            if displacement is not None:
                saved_paths["grid_displacement"] = _save_fits_image(displacement, "_displacement.fits")
            else:
                logger.warning("Displacement not computed or available in solver. Skipping save.")
            del displacement
            _drop_device_grid(solver, "_displacement")

        if "reconstructor_object" in save_options:
            if self.dist_env.is_distributed:
                # The pickled solver would only contain this rank's slab (and
                # the live NCCL/MPI handles are not picklable).
                logger.warning("reconstructor_object save is skipped in distributed mode.")
            else:
                path = str(output_folder / (base_name + "_reconstructor.pkl"))
                with open(path, "wb") as f:
                    pickle.dump(self.reconstructor, f)
                saved_paths["reconstructor_object"] = path
                logger.info("Saved reconstructor object to {0}".format(path))

        return saved_paths

    def _save_catalogs(
        self, output_folder: Path, base_name: str, save_options: set, release: bool = False
    ) -> Dict[str, str]:
        """Save the reconstructed catalogues, one tracer type at a time.

        Data then randoms are processed sequentially: each catalogue's tracer
        displacement (``s = x_initial - x_reconstructed``, when requested) is
        computed, written, and -- when ``release`` is set -- its position arrays
        are dropped, before moving to the next. This keeps the two catalogues'
        transients from being live at once.
        ``release`` is used by :meth:`run`; :meth:`save_outputs` leaves it False
        so its step-by-step callers keep their intermediates.
        """
        saved_paths: Dict[str, str] = {}
        want_catalogs = "catalogs" in save_options
        want_displacements = "tracer_displacements" in save_options
        if not want_catalogs and not want_displacements:
            return saved_paths

        fmt = str(self.config.output.get("format", "fits")).lower()
        ext = "parquet" if fmt == "parquet" else "fits"

        def _process(is_data: bool) -> None:
            pos_xyz = self.data_pos_xyz if is_data else self.random_pos_xyz
            rec_xyz = self.data_rec_xyz if is_data else self.random_rec_xyz
            rec_ra = self.data_rec_ra if is_data else self.random_rec_ra
            rec_dec = self.data_rec_dec if is_data else self.random_rec_dec
            rec_z = self.data_rec_z if is_data else self.random_rec_z
            label = "data" if is_data else "random"

            # Displacements only feed the catalogue columns, so compute them only
            # when the catalogue is actually written.
            displacements = None
            if want_catalogs and want_displacements:
                assert pos_xyz is not None and rec_xyz is not None
                logger.info("Calculating %s tracer displacements.", label)
                displacements = pos_xyz - rec_xyz

            if want_catalogs and self.dist_env.rank == 0:
                path = str(output_folder / (base_name + "_" + label + "." + ext))
                self.catalog.write_output(
                    path=path,
                    is_data=is_data,
                    reconstructed_radec=(rec_ra, rec_dec),
                    reconstructed_redshift=rec_z,
                    displacements=displacements,
                    fmt=fmt,
                )
                saved_paths[label + "_catalog"] = path
                logger.info("Saved %s catalog to %s", label, path)

            if release:
                # These arrays are now on disk; drop them before the next tracer.
                if is_data:
                    self.data_pos_xyz = self.data_rec_xyz = None
                    self.data_rec_ra = self.data_rec_dec = self.data_rec_z = None
                else:
                    self.random_pos_xyz = self.random_rec_xyz = None
                    self.random_rec_ra = self.random_rec_dec = self.random_rec_z = None

        _process(is_data=True)
        _process(is_data=False)
        return saved_paths

    def _save_metadata(self, output_folder: Path, base_name: str) -> Dict[str, str]:
        """Write the run configuration as a metadata sidecar file."""
        saved_paths: Dict[str, str] = {}
        if self.config.output.get("save_metadata", True) and self.dist_env.rank == 0:
            metadata_path = output_folder / (base_name + "_metadata.txt")
            payload = asdict(self.config)
            if self.reconstructor is not None:
                # Resolved beta (the config holds it only if given).
                given = self.config.reconstruction.get("beta") is not None
                payload["beta"] = {"value": float(self.reconstructor.beta),
                                   "source": "given" if given else "f/bias"}
            if self.cone_frame is not None:
                # The saved grids live in the cone frame whatever happens, so
                # without the matrix beside them they cannot be put back on the sky.
                payload["cone_frame"] = self.cone_frame.to_dict()
            metadata_path.write_text(str(payload), encoding="utf-8")
            saved_paths["metadata"] = str(metadata_path)
        return saved_paths

    def _release_reconstruction_grids(self) -> None:
        """Drop the solver and cached delta grids, then reclaim GPU memory.

        These are the largest arrays in the run (the displacement/potential
        fields and the overdensity grid) and are CuPy device arrays on the GPU
        path. Dropping the Python references lets CuPy's pool reclaim them; the
        pool is then returned to the driver so the freed device memory is
        actually available again.
        """
        if self.reconstructor is not None:
            self.reconstructor._solver = None
            density_manager = getattr(self.reconstructor, "_density_manager", None)
            if density_manager is not None:
                density_manager._delta_on_mesh = None

        if self.config.reconstruction.get("device", "cpu") != "gpu":
            return
        try:
            import cupy as cp
        except ImportError:
            return
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    def save_outputs(self) -> Dict[str, str]:
        """Save all configured outputs into the output folder (non-progressive).

        :meth:`run` instead interleaves saving with memory release; this method
        is kept for callers that drive the pipeline step by step and want every
        output written in one shot without freeing intermediate arrays.
        """
        if self.data_rec_xyz is None or self.random_rec_xyz is None:
            self.reconstruct()
        if self.data_rec_ra is None or self.random_rec_ra is None:
            self.convert_back()

        output_folder, base_name, save_options = self._prepare_output()

        saved_paths: Dict[str, str] = {}
        saved_paths.update(self._save_catalogs(output_folder, base_name, save_options))
        saved_paths.update(self._save_grids(output_folder, base_name, save_options))
        saved_paths.update(self._save_metadata(output_folder, base_name))

        self.dist_env.barrier()

        logger.info("Saved outputs: {0}".format(list(saved_paths.keys())))
        return saved_paths

    def run(self) -> Dict[str, str]:
        """Run the full reconstruction pipeline with progressive memory release.

        Outputs are written as soon as their inputs are final, so the heavy
        solver grids and Cartesian position arrays can be dropped mid-run instead
        of being held until the end. On the GPU path the freed CuPy buffers are
        also returned to the device memory pool.
        """
        output_folder, base_name, save_options = self._prepare_output()
        saved_paths: Dict[str, str] = {}

        # 1. I/O + coordinate conversion.
        self.load_catalogs()
        self.convert_to_xyz()
        
        # 2. Reconstruction (builds the solver and the displacement grid).
        self.reconstruct()

        # 3. Save the grids + pickle, then release the solver/delta grids (the
        #    heaviest arrays -- CuPy device arrays on GPU).
        saved_paths.update(self._save_grids(output_folder, base_name, save_options))
        self._release_reconstruction_grids()
        # Tracer positions are only needed later for tracer displacements.
        if "tracer_displacements" not in save_options:
            self.data_pos_xyz = None
            self.random_pos_xyz = None

        # 4. Convert back to sky coordinates, then save catalogues. With
        #    release=True, _save_catalogs drops each catalogue's position and
        #    reconstructed arrays as soon as it is written.
        self.convert_back()
        saved_paths.update(
            self._save_catalogs(output_folder, base_name, save_options, release=True)
        )

        # 5. Metadata (cheap, no large arrays).
        saved_paths.update(self._save_metadata(output_folder, base_name))

        # All ranks leave together (rank 0 may still be writing files).
        self.dist_env.barrier()

        logger.info("Saved outputs: {0}".format(list(saved_paths.keys())))
        return saved_paths
