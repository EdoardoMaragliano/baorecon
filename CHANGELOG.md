# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Multi-GPU reconstruction on one node (`feat/multigpu` merged): the mesh is
  split in x-slabs, one MPI rank per GPU, with the FFTs, the mass assignment
  (ghost zones) and the displacement read-out distributed over NCCL. Launch
  with `mpirun -np P` and pass `dist=auto_dist_env()` to `BAOReconstructor`
  (the YAML pipeline does it by itself), or use `run_multi_gpu` from a
  notebook. GPU iFFT solver only; per-GPU memory scales as ~1/P. New extra
  `pip install -e ".[multigpu]"` (mpi4py); see `docs/multigpu.md`.
- `FFTSolverGPU` fuses the k-space scaling `-i k_a / k^2` into one elementwise
  kernel evaluated from the 1-D wavevectors: no `inv_k2` half-grid and no
  scaled complex scratch are materialised any more.

- Multigrid convergence control: `MultigridSolver` (and `BAOReconstructor`
  through `solver_args`) accepts `tol` and `max_cycles` (default 50). With
  `tol` the fine level cycles until the relative residual is at most `tol`,
  and warns when it stagnates or runs out of cycles. Without it the fixed
  schedule is unchanged. Either way the solver now reports `residual`,
  `residual_history` and `converged`. The residual is measured with its mean
  removed, which the periodic operator cannot touch. In float32, use `tol`
  with `smoother="mcgs"`: the Jacobi residual stalls at ~1e-4-1e-3 because of
  the mean of its source, with no effect on the displacement.

### Changed
- `BAORECON_FFT_THREADS` now bounds the `scipy.fft` transforms of the CPU
  iFFT solver and of the Gaussian smoothing too (`workers`), not only FFTW.
  Until now those transforms always used every core (`workers=-1`), so the
  thread limits of a run never applied to the FFT stage; unset, the
  behaviour is unchanged.
- `MultigridSolver` with `smoother="mcgs"` defaults to `v_cycles=4`,
  `n_smooth=3` (Jacobi keeps 6 and 5). Calibrated at N=512 in float64: mcgs
  reaches the Jacobi residual and displacement error in about half the time.
  Both remain overridable when constructing `MultigridSolver` directly.
- `MultigridSolver` with `smoother="mcgs"` subtracts the mean of
  `delta_on_mesh` before the solve, on a copy. The periodic operator cannot
  represent a constant source, and multicolour Gauss-Seidel folds the
  unsolvable part into the displacement by an amount that depends on the
  sweep count: 0.10 Mpc/h on a 64^3 test field at the (4, 3) default versus
  0.017 at (6, 5), against 0.0014 once the mean is removed. Jacobi is
  unchanged: its constant diagonal turns the same component into a uniform
  offset of the potential, which the gradient removes.
- mcgs also subtracts the mean of the residual after every fine-level cycle
  (the demeaning moved from `MultigridSolver` into `solve_fmg`, still on a
  copy; the constant removed is `removed_constant`). With a radial line of
  sight and beta > 0 the operator is not symmetric and the solvable source is
  delta minus a *weighted* mean, not the plain one: after removing only the
  plain mean, mcgs stalled at a relative residual of ~1e-5 and its
  displacement differed from Jacobi's by ~1e-5. The correction converges to
  the weighted mean; in float64 mcgs now reaches 1e-13 and agrees with
  Jacobi to ~5e-12. Fixed line of sight is unaffected (there the plain mean
  is already the right one).
- README trimmed to an overview: the step-by-step and standalone-solver usage
  now lives in `examples/bao_reconstructor_walkthrough.ipynb` (new section 9),
  the thread-control reference in `docs/threading.md`, and the documentation
  map links every package README.
- `examples/bao_pipeline_parfile.ini` and `bao_pipeline_example.yaml` drop the
  design notes and history of earlier versions; keys and values are unchanged.
  The YAML example no longer carries the inert `masking.apply_mask` block.

## [0.10.0] - 2026-12-02

### Added
- `BAOReconstructor` takes `beta`, the RSD parameter handed to the solver,
  independent of `f` and `bias` and defaulting to `f / bias` (read back through
  the read-only `beta` property; `print_info` says whether it was given). The
  three numbers now have one role each: `bias` is the amplitude of the observed
  field and only normalises the density, `beta` drives the solver, and `f` --
  the true growth rate -- enters only the line-of-sight term of the shift. This
  is what a sample with purity `P` (uniform interlopers) needs: divide by
  `b * P`, solve with `f / b`, shift with the true `f`, which the old two-number
  interface could not express. baorecon itself knows nothing about purity.
  Unlike `pyrecon`'s `set_cosmo(beta=...)`, `beta` does not override `f`. It is
  a keyword at the end of the signature, so positional calls are unaffected; a
  negative or non-finite value is a `ValueError`, and a value given in real
  space is ignored with a warning. `reconstruct_positions` forwards it, both
  pipelines read `reconstruction.beta` (absent means the default), and the INI
  front-end accepts `beta` in `[Recon]`.
- `DensityManager` takes `bias` (default 1.0) and returns `delta_obs / bias`.
  The bias multiplies the scratch random-density denominator just before the
  existing division, so there is no extra pass over the grid and no allocation;
  a missing or non-positive bias is a `ValueError`.

### Changed
- The solvers never see `f` or the bias. `PoissonSolver`, `FFTSolverCPU`,
  `FFTSolverGPU`, `MultigridSolver` and `_pyfftw_cpu.displacement_inplace` take
  `beta` instead of `f, bias`, and expect `delta_on_mesh` to be already divided
  by the bias. The FFT solvers' Burden correction uses `-beta` where it used
  `-f` against a `1 / (bias k^2)` kernel, `build_inv_k2` loses its `bias`
  argument, and the multigrid no longer divides the potential by the bias after
  the solve (the in-place division described under 0.9.0 is gone with it).
  Shifted positions agree with 0.9.0 to rounding: on the CPU to 1 ulp for the
  FFT solvers and a few ulp for the multigrid, on the GPU within run-to-run
  noise, for radial and fixed lines of sight in real and redshift space.
- `BAOReconstructor.delta_on_mesh`, and therefore the `grid_density` product
  the pipelines save, is `delta_obs / bias` rather than `delta_obs`.

### Fixed
- `BAOReconstructor` passed only `smoother` from `solver_args` to the
  multigrid, silently dropping `v_cycles`, `n_smooth` and `damping`. They are
  now forwarded, and an unknown multigrid option raises `TypeError`.
- The multigrid built its coarse levels without a `dtype`, so they fell back to
  float32: a float64 run computed the whole coarse-grid correction in float32
  while the fine level and the shared scratch were float64. Rescaling the source
  changed the float64 potential by ~2e-9 relative; it is now ~1e-15, like the
  FFT solver. float32 runs are unchanged.

## [0.9.0] - 2026-11-10

### Added
- `generate_gaussian_map` and `generate_lognormal_map` take `seed=None`. An
  integer draws the white noise behind the field from a private
  `np.random.default_rng(seed)`, making the field reproducible regardless of
  the global NumPy state; `None` keeps the previous behaviour (global
  generator, so `np.random.seed` still applies).
- `baorecon.utils.reductions.position_bounds`: the per-axis minimum and maximum
  of an `(N, 3)` catalogue in one parallel numba pass, with the same bits as
  numpy in the array's own dtype. `positions.min(axis=0)` on a C-contiguous
  array goes through numpy's generic iterator one element at a time (24 s on
  346 M rows, twice over, five times a run); this takes 0.2 s at 16 threads.
  Every bound in the package goes through it (`check_boxsize`,
  `set_boxsize_from_positions`, `set_boxcentre_from_positions`, the
  `DensityManager` extent, the engine's box centre), and the position
  validation compares six numbers instead of building two catalogue-sized
  boolean masks. DR1 TEST6: `choose_grid` 1.3 s -> 0.0 s, solve 5.6 s -> 3.6 s.
- `baorecon.utils.formatters.weights_in`: a float weight column no wider than
  the working precision is kept as it is, by reference; a wider or non-float
  one is cast down to it. The mass-assignment kernel multiplies the weight
  into the mesh's precision, so promoting a float32 weight beforehand was
  exact but bought only a catalogue-sized copy in a float64 run (76 MB ->
  38 MB on DR1 TEST6, 1.4 GB on 346 M randoms). The density is the same to the
  bit.
- `baorecon.utils.numba_flags.FASTMATH` (`{"nnan", "ninf", "nsz"}`), the
  fast-math subset that does not let LLVM contract or reorder the arithmetic.
- The test workflow runs on pushes and pull requests to `collab` as well as
  `main`.

### Changed
- Mass assignment and read-out work straight from the survey frame.
  `DensityManager` no longer keeps a box-frame copy of the two catalogues for
  the whole solve: the kernels take the box's lower corner (`min_corner`) and
  move each coordinate to the box frame as they read it, in the same dtype, so
  every grid and every displacement is the same bit for bit as before. `assign`
  and `readout` take `survey_frame=True`, `interpolate_vector_field` takes
  `min_corner`, the potential-differentiation kernels take `min_corner` and
  `pbc`, every solver's `read_displacement_at` takes `survey_frame`
  (`PoissonSolver` now carries `pbc`, which the multigrid solver did not know),
  and `data_pos_box`/`random_pos_box` are properties computed on request. `pbc`
  governs the coordinate and the stencil alike: a periodic box wraps the
  coordinate into `[0, boxsize)` and wraps the stencil, a non-periodic one does
  neither. DR1 TEST6 float64: solve peak 2.09 -> 1.84 GB, 4.9 -> 4.2 s; at
  346 M randoms the two `(N, 3)` copies were 16 GB. The two helpers that cast
  the corner to the positions' dtype (one in `mas/_interface.py`, a twin on
  `PoissonSolver`) are gone; each call site has the one expression.
- The 18 catalogue kernels (`mas/cpu.py`, `field_ops/cpu.py`, `utils/frames.py`)
  use `numba_flags.FASTMATH` instead of `fastmath=True`. Full fast-math let
  LLVM contract and reorder the arithmetic differently for different
  specialisations of the same source and even from one compilation to the
  next: the shift and rotation kernels moved 0.1-11 % of the float32 positions
  by one ulp every time numba rebuilt them, hidden by the on-disk cache. The
  grid kernels keep `fastmath=True`. Verified on DR1 TEST6: old and new code
  give identical products in float32 and float64, two fresh compilations
  agree, and the kernels run as fast.
- A run is reproducible bit for bit. The reconstructor hands its dtype to the
  multigrid solver, which was being built at its own default (float32)
  whatever the run's precision, so a float64 run solved in single precision
  and a 1e-16 wobble in the density became a last-bit flip in the products;
  its two remaining float32 literals (the box, the cell size) follow the dtype
  too, and the potential, the displacement and the shifted positions come out
  at the working precision. The line-of-sight direction sums are chunked in a
  fixed way and added in a fixed order, so the cone axis is the same bits on
  any number of threads (a `prange` reduction added the threads' partial sums
  in whatever order they finished). DR1 TEST6 in float64, 10 threads against
  16: frame, positions, density, potential and shifted positions identical.
  The float32 products are unchanged.
- The CPU kernels (mass assignment, read-out, interpolation, gradient,
  line-of-sight projection) are compiled with `cache=True`, so a cold process
  reuses the machine code numba wrote to `__pycache__` instead of recompiling
  (~1.5-2 s per run on the DR1 workload). Where the cache directory is not
  writable numba compiles as before, silently.
- The multigrid solver divides the potential by the bias in place: `np.divide`
  allocated a second full grid for `phi / bias` while the fine-level solution
  array was still alive. Same result, one transient grid less after the solve
  (not at the peak, which is the density step).

### Fixed
- `utils.mock_generator`: the Gaussian field behind `generate_gaussian_map` and
  `generate_lognormal_map` is now drawn as the FFT of real white noise scaled by
  `sqrt(P(k) V / N^3)` (shared `_gaussian_field_fourier`). The previous
  amplitude-and-phase drawing filled the `rfftn` half-space independently, so on
  the self-conjugate planes `k_z = 0` and `k_z = Nyquist` `delta(k)` and
  `delta(-k)` were unrelated; `irfftn` symmetrises them silently and their power
  was halved. Since the `k_z = 0` modes add coherently along the `z` axis, the
  field lost a constant ~`(1/2piL) int k P dk` of correlation for separations
  along `z` (about 0.01 for a 1 Gpc/h box with b=2 at z=1), i.e. a spurious
  quadrupole when `z` is the line of sight. The moduli were also half-normal
  rather than Rayleigh. `generate_lognormal_map` now clips negative values of the
  Gaussian-field spectrum (the transform of `log(1+xi)` is not positive-definite)
  instead of taking the square root of a complex array. Seeds give different
  fields than before.
- `BAOReconstructor.run_reconstruction` compared the solver *object* with the
  string `'multigrid'`, so the branch meant for the multigrid solver never ran
  and every multigrid reconstruction also built the `(nx, ny, nz, 3)`
  displacement mesh -- three times the potential in memory (12.9 GB at
  1024^3), never read, since the multigrid read-out differentiates the
  potential at the tracer positions. The check now uses the solver type;
  multigrid builds only the potential, the FFT solvers only the displacement.
  Results are unchanged.

### Removed
- `_RawMultigrid.solve` (plain V-cycles with a residual computed every fifth
  cycle and discarded): unused by the package, which solves through
  `solve_fmg`. The V-cycle convergence tests drive `_v_cycle_recursive`
  directly.

## [0.8.1] - 2026-11-03

### Added
- A template-driven FITS writer. `CatalogBackend.write` takes `template`, `hdu`
  and `strict`; given a template the FITS backend builds the output against that
  file's schema instead of writing the frame as it stands, inheriting column
  order, `TFORM`, `TUNIT`, `TDIM`, the non-structural header keywords, the
  primary HDU and every other HDU. `CHECKSUM`/`DATASUM` describe the data block,
  so copying them from a template with a different number of rows would produce
  a file that fails its own verification; they are recomputed instead, and only
  for a template that had them. Without a template nothing changes -- the
  historical `Table.from_pandas(df).write(path)` path is untouched, and Parquet
  ignores all three arguments, as it already ignores `hdu` on read. Select it
  with `[Output] template = input`, which resolves per tracer to the catalogue
  that tracer was read from; `Catalog.write_output` does the resolving, so the
  two pipelines needed no change. `strict` decides what happens when the frame
  and the template disagree on the column set: by default extra columns are
  appended (the `S_X`/`S_Y`/`S_Z` of `tracer_displacements`) and absent ones are
  filled at the template's dtype (what `keep_cols` leaves out), while `true`
  makes either an error -- for callers whose output must stay substitutable for
  its input. The row count is never constrained, because the case this exists
  for is writing a masked catalogue back against the file it came from.
  A template only transfers a schema between files of the same format, so a
  non-FITS template handed to the FITS writer is a `ValueError` naming the
  configuration that caused it rather than astropy's "No SIMPLE card found" from
  somewhere inside `fits.open` -- reachable with Parquet inputs, a FITS
  `output.format` and `template = input`. Parquet output logs the template it is
  ignoring, because one that quietly does nothing is worse than one that does
  something unexpected.
- The randoms may name their coordinate columns differently from the data.
  `ColumnMapping` gains `ra_random`/`dec_random`/`redshift_random`, read from
  `[Catalog.Random]`'s `coord1`/`coord2`/`coord3` and from a
  `columns.coordinates.random` block in the YAML; unset, they inherit the data
  names, so nothing written before this changes meaning. Use
  `ColumnMapping.coordinates(is_data)` rather than the attributes -- the
  fallback is applied there, and both the read and the output table go through
  it, so a random written back keeps its own spelling. This lets observed data
  be paired with randoms written to another convention, which the loader used to
  reject outright.
- `CatalogConfig.cosmology_extra`: the `[Cosmology]` parameters
  `create_cosmology` cannot take -- `ns`, `sigma8`, `Omega_L`, `Omega_k`,
  `Omega_r`, `w0`, `N_eff`, `h`, and `As`/`Omega_nu` where the parfile supplies
  them -- reported under canonical names instead of validated and dropped.
  `cosmology` stays exactly the call payload it always was, because it is
  splatted into `create_cosmology`. Reconstruction never reads the new field: it
  asks the background only for a comoving distance. It is there for codes
  layered on top that need more, such as the linear power spectrum behind a
  growth rate, which until now had to re-read the parfile for itself.
- Test coverage for three things that had none. `rec-iso` was never constructed
  anywhere in the suite although it takes its own branch in `_shift_randoms`;
  it is now covered by what *distinguishes* it from `rec-sym` — in redshift space
  the two must give identical data and differing randoms, in real space identical
  randoms — so a dead branch would fail rather than pass. `reconstruct_positions`,
  the one-line API the README leads with, is checked against an explicitly built
  `BAOReconstructor`. And the two pipeline implementations are pinned to each
  other stage by stage and on their written products; they had drifted to 86% vs
  39% coverage, which matters because every wiring change has to be made twice.
- `assign` and `readout` coverage across NGP/CIC/TSC, periodic and non-periodic,
  serial and chunked. The suite had leaned on CIC with `pbc=True` while survey
  runs are `pbc=False`; mass conservation is now asserted for particles sitting
  on the box faces, where the non-periodic clamp actually applies.

- `reconstruction.align_cone` (YAML and INI, default `false`) wires `ConeFrame`
  into both pipelines. The rotation lives in the coordinate layer, paired with
  `convert_to_xyz`/`convert_back` -- already the symmetric pair that puts a
  catalogue into the frame the solver works in and takes it back out -- so
  `BAOReconstructor` is untouched and its `boxsize` and `los` keep meaning what
  they meant, in the one frame it ever sees. The box is measured after the
  rotation, so it is the tighter one. The frame is built from the *randoms*, by
  whichever route the input path allows: from the angles for `ra_dec_z` (while
  they are still alive, before `convert_to_xyz` releases them) and from the
  positions for `cartesian`, which has no angles at all. `convert_back` also
  un-rotates the *pre*-reconstruction arrays while they live, since
  `_save_catalogs` forms the tracer displacements as `pos_xyz - rec_xyz` and
  that subtraction would otherwise straddle two frames. The matrix is written
  into the metadata sidecar, without which the saved grids -- which stay in the
  cone frame -- cannot be put back on the sky. Alignment is logged at INFO with
  the footprint centre in RA/DEC, and at DEBUG before and after: after the
  rotation the centre is at `DEC = +90` (the z axis is the pole; RA is degenerate
  there, and the centre does *not* land on RA/DEC = 0,0), reported with the
  residual misalignment.
- `baorecon.utils.frames.ConeFrame`: the rotation that aligns a survey cone's
  mean line of sight with the `z` axis, so an off-axis lightcone (up to ~150
  degrees from `z`) is left with only its own angular radius. The payoff is a
  compact bounding box -- the same mesh resolves the cone with fewer cells --
  while a local line of sight is unaffected, being equivariant under rotation.
  Built from sky coordinates (`from_angles`), from Cartesian positions
  (`from_positions`, the only route for catalogues that are already Cartesian),
  or from an explicit axis (`from_direction`, e.g. to share one geometry across
  redshift bins). Being a pure rotation about the origin it applies unchanged to
  positions and to displacement fields; `rotate(a, out=a)` works in place, which
  avoids a second multi-hundred-megabyte buffer on a large random catalogue.
  `to_dict`/`from_dict` carry the matrix into the run metadata, without which
  saved grids -- which live in the cone frame -- cannot be put back on the sky.
  `angular_radius` reports the cone's half-opening angle, the scale at which a
  fixed-axis line of sight stops being a good approximation.
  The frame carries a working `dtype` like the rest of the package (default
  `float32`; `from_positions` follows the catalogue) and never casts the
  catalogue: `rotate` refuses a mismatched array rather than allocating a
  full-size copy or silently changing the pipeline's precision, and `astype`
  moves the frame's nine numbers instead. Strided arrays are read in place, so
  passing a view does not materialise it.
  Storage precision and accumulation precision are kept distinct: the direction
  sum and the matrix construction are always float64 (three scalars and nine
  numbers, so no memory cost) before being cast down. Summing float32 unit
  vectors along axis 0 of an `(N, 3)` array skips numpy's pairwise summation and
  put the axis 23 degrees off in testing, silently.
  The matrix matches ZAtools' `Rotate_cone` elementwise, so replacing that
  implementation is a no-op. Not yet wired into `ReconstructionPipeline`.
- `CatalogConfig.from_ini` reads a 2PCF/Euclid-style INI parameter file, and
  `CatalogConfig.from_file` dispatches on the extension (`.ini`/`.par`/`.parfile`
  go to the INI loader, anything else to the YAML one), so
  `ReconstructionPipeline` takes either format with no call-site change. The
  `[Cosmology]` block keeps the 2PCF spelling verbatim so one block can serve
  both codes, and the loader translates. `examples/bao_pipeline_parfile.ini` is
  the annotated template; `tests/test_config_ini.py` asserts it stays equivalent
  to the YAML example.
- The pipeline accepts catalogues whose columns already are Cartesian x/y/z, via
  `coordinate_system.input = "cartesian"` (`CARTESIAN` in the parfile). The sky
  conversion is skipped in both directions, so no cosmology enters that path and
  the reconstructed positions are the output as-is.

### Changed
- `CatalogBackend.write` now takes `template`, `hdu` and `strict` after its two
  positional arguments. Callers are unaffected -- the new parameters are keyword
  with defaults, and without a template the written file is what it was before.
  Backends implemented outside the package are not: an override with the old
  two-argument signature still satisfies the abstract method, so the class
  instantiates and fails later with a `TypeError` when the pipeline writes. Both
  in-tree backends are updated.
- `reconstruct_positions` names `solver_type` (default `"multigrid"`, unchanged —
  note the example parfiles configure `"ifft"`, so a call here and a pipeline run
  do not pick the same solver unless one of them says so). `n_iterations` moves to
  `**kwargs`, where it now works; the signature had promoted a solver-specific
  option above the choice of solver itself.
- `[Recon]` now rejects a key nothing reads, naming it and listing the known
  ones. Everywhere else the INI loader still steps over what it does not
  recognise, and deliberately: reconstruction and the 2PCF keep separate
  parameter files in the same format, with `[Catalog.*]` and `[Cosmology]`
  largely in common, and those blocks are copied across carrying keys this code
  does not read (`density`, `mask`, `name`, `om_k`, `N_eff`). `[Recon]` is the
  exception because it has no counterpart in the 2PCF file -- nothing is ever
  copied into it -- so an unrecognised key there is a typo, and silently
  dropping it meant a run that used the default while the file said otherwise. This is the same
  decision already taken for `BAOReconstructor`'s keyword arguments, now applied
  to the parameter file. A code layered on top puts its settings in a section of
  its own: unknown sections remain ignored, and that is the extension point.

- `BAOReconstructor` reads Psi at the box-frame positions the `DensityManager`
  already holds instead of re-running `survey_to_box_frame` on the survey-frame
  catalogues (one (N, 3) pass and one temporary copy less per catalogue; output
  bit-identical).
- The RSD term and the tracer shift are fused into one parallel numba kernel,
  `field_ops.shifted_positions_rsd` (`pos - (psi + f (psi . n) n)`, radial or
  fixed line of sight, `f = 0` in real space). The previous path (norm, unit LOS,
  `project_vector_field`, two more numpy passes) was single-threaded and held
  ~6 (N, 3) temporaries: at 10M tracers it goes from 1.6 s to 20 ms and the
  transient peak from 6 to 2 arrays. `interpolate_displacement` and
  `get_rsd_displacement` are unchanged and remain the public two-step API; the
  fused result agrees with them to rounding (1 ulp).

### Fixed
- The GPU CIC/TSC read-out of the displacement field (`field_ops/gpu.py`, used by
  `FFTSolverGPU.read_displacement_at`) ignored `pbc` and **always wrapped**, so a
  `device="gpu", pbc=False` reconstruction read Psi from the far face of the box
  for tracers in the last cell of any axis: shifted positions there were off by
  up to the local displacement (several Mpc/h) with respect to the CPU. The two
  kernels now take `pbc` (wrap when true, clamp to the boundary cell when false)
  and use `floor` for the CIC cell index, matching `field_ops/cpu.py`; the
  same fix the 0.5.0 release applied to the `baorecon.mas` GPU kernels. CPU and
  GPU reconstructions now agree at float32 precision for `pbc` true and false
  (`tests/test_fft_solver.py::test_reconstruction_cpu_gpu_agree`).
- The `[Cosmology]` check described a cosmology other than the one integrated.
  It required `om_radiation = 0`, on the grounds that a flat LCDM fixes it, and
  compared `om_vac` with `1 - om_matter`. But `FlatLambdaCDM` is built with
  `Tcmb0 = 2.7255` by default, so astropy derives Omega_r from `Tcmb` and `h`
  (with its own N_eff = 3.04; the parfile's `N_eff` is not read) and integrates
  it, and the dark energy is `1 - om_matter - Omega_r`. The distances were right
  for the cosmology built; the check was not. It refused the true value (the 2PCF
  DR1 block's `om_radiation = 9.259e-05`), and silently accepted
  `om_radiation = 0`, which does not switch radiation off: someone writing it to
  mean "no radiation", as for the CommonLibs, got distances ~1e-4 away from the
  ones they expected, with no warning.

  `om_radiation` is now compared with the Omega_r astropy derives and refused if
  it is more than 1% away (N_eff conventions alone account for a few 1e-3; 1%
  moves distances by ~1e-6). `om_radiation = 0` is accepted only with
  `Tcmb = 0`, which is what actually switches radiation off. `om_vac` is compared
  with `1 - om_matter - Omega_r`, still as a warning, at a tolerance (1e-5) that
  can tell the two apart. Neither key is an input -- `Tcmb` is. The example
  parfile and YAML now carry the consistent values (`om_radiation = 9.2819e-05`,
  `om_vac = 0.6824072`) and say so. Parfiles with `om_radiation = 0` and
  `Tcmb > 0` will now fail to load.

- `n_iterations` was accepted everywhere and ingested nowhere. `BAOReconstructor`
  declared `**kwargs` and never stored them, so the keyword — passed by
  `reconstruct_positions`, by `ReconstructionPipeline.build_reconstructor`, and
  documented as a parfile key in `examples/bao_pipeline_parfile.ini` — reached the
  constructor and stopped there. The iterative FFT solver reads `solver_args`, so
  it ran at its internal default of 3 whatever the caller or the parfile asked
  for. `n_iterations` is now an explicit `BAOReconstructor` argument merged into
  `solver_args` (an explicit `solver_args` entry still wins), and all three routes
  take effect. Results are unchanged for anyone who left it at the conventional 3.

  `BAOReconstructor` now **rejects** keywords it does not recognise instead of
  dropping them, which is what let this hide. The error names them and, where it
  can tell, says where they belong: solver options in `solver_args`, `align_cone`
  in `ReconstructionPipeline`. Callers passing extra keywords that never did
  anything will start seeing a `TypeError` — which is the point, since silently
  ignoring `align_cone=True` let a caller believe the catalogue had been aligned.

- `interpolate_cic_vector` and `interpolate_tsc_vector` (CPU) read a single mesh
  size off axis 0 (`nmesh = field.shape[0]`) and used it for all three axes. The
  per-axis `boxsize` was honoured, the per-axis `nmesh` was not, so on any grid
  whose axes differ the cell size was wrong on two of them and the node indices
  were wrong with it — and where axis 0 is the longest, the non-periodic clamp
  ran past the end of a shorter axis, reading out of bounds (njit, no bounds
  checking). Both now take `nx`, `ny`, `nz` from `field.shape`.

  These are the read-out for the FFT solvers (`FFTSolverCPU.read_displacement_at`),
  so **every FFT reconstruction on a non-cubic mesh returned wrong displacements
  at the tracers**. Measured on a Flagship z1 run at `nmesh = (224, 320, 320)`:
  the median |Psi| went from 2.385 to 4.362 Mpc/h, and the FFT and multigrid
  read-outs went from a correlation of 0.04 to 1.00. Runs with a scalar `nmesh`
  are unaffected — the mesh is cubic then, and `field.shape[0]` is right for
  every axis — which is why this survived: a non-cubic `nmesh` only arises from
  `cellsize` or an explicit length-3 `nmesh`. The GPU kernels already derived the
  three sizes separately and were never affected.

  The existing rectangular-box tests varied `boxsize` while keeping `nmesh`
  cubic, the one rectangular case that cannot catch this. `tests/test_rectangular_box.py`
  now covers per-axis `nmesh`: interpolation of an exact analytic field on four
  grid shapes, and agreement between the FFT and multigrid *read-outs* at tracer
  positions (independent implementations — the FFT interpolates its displacement
  grid, the multigrid differentiates the potential).
- `tests/test_solver_equivalence.py` compared two zero fields. Its
  `_gaussian_bump` used `sigma = 0.05` on a unit-spaced grid, centred between
  nodes: sampled on the grid it peaked at 7e-66, both solvers returned a zero
  displacement, and `np.allclose(0, 0)` passed without comparing anything. The
  bump is now three cells wide and centred on a node, and a `_assert_not_vacuous`
  guard fails if either displacement collapses to zero again.

### Removed
- The dead `frame` parameter (`frame="icrs"`) is gone from `radec_z_to_xyz`,
  `xyz_to_radec_z` and the pipeline call sites, together with the unused
  `SkyCoord` import. These transforms have always been direct
  spherical <-> Cartesian numpy operations with no frame handling; the parameter
  promised behaviour that did not exist.

## [0.7.0] - 2026-07-27

### Added
- `read_displacement_at` is now implemented on the FFT solvers
  (`FFTSolverCPU`/`FFTSolverGPU`): it interpolates the spectral displacement grid
  at the requested positions and returns a host `(N, 3)` array, matching the
  multigrid solver. The GPU solver keeps the field on the device and brings only
  the per-particle result back to host.
- The FFT solvers accept `pbc` as a constructor argument, so the periodic-wrap
  behaviour of the displacement read-out is configured on the solver instead of
  the caller.
- `BAOReconstructor.interpolate_displacement` (real-space displacement at the
  tracer positions) and `BAOReconstructor.get_rsd_displacement` (the RSD
  contribution to the displacement) are now public, documented methods.

### Changed
- `BAOReconstructor` reads every solver out through the single
  `read_displacement_at` interface instead of branching on `solver_type`; the
  FFT/multigrid difference (interpolate a spectral Psi grid vs. differentiate the
  potential on the fly) is now hidden behind the solver.
- Mass-assignment-scheme (`MAS`) case handling is standardized through
  `format_mas` across the FFT and multigrid solvers.

## [0.6.0] - 2026-07-20

### Added
- `grid_density` pipeline output option: saves the overdensity field
  (`delta_on_mesh`) as a FITS image, alongside the existing `grid_potential` and
  `grid_displacement` grid outputs. Follows the same host-copy-then-release
  pattern on the GPU path, and is skipped (kept intact) when
  `reconstructor_object` is also requested.
- `ReconstructionPipelineInteractive` (exported as
  `baorecon.pipeline.ReconstructionPipelineInteractive`): a memory-retaining
  mirror of `ReconstructionPipeline` for interactive/notebook use, replacing the
  old, unexported `bao_pipeline_straight.py`. Every intermediate array (raw and
  Cartesian positions, reconstructed positions, solver grids) stays reachable on
  the object instead of being released mid-run.
- Packaging: adopted a PEP 621 `pyproject.toml` with `test`/`notebook`/`gpu`/`docs`
  optional-dependency extras and a version dynamically single-sourced from
  `baorecon.__version__`; `setup.py` and the `requirements/*.txt` files are
  removed. CI now installs via these extras and tests Python 3.10-3.12, and the
  Sphinx docs version is single-sourced the same way.

### Fixed
- `examples/run_bao_pipeline.py` now prints every path returned by
  `pipeline.run()` instead of assuming a fixed `(data_path, random_path)`
  two-tuple, which broke once `run()` started returning the full `saved_paths`
  dict.

## [0.5.0] - 2026-07-08

### Added
- Streamed radial (`LocalLOS`) projection promoted to shared infrastructure in
  `baorecon/solvers/fft/_radial_stream.py`: the per-cell radial versor
  `n̂ = x/|x|` is evaluated on the fly and the potential gradient is projected and
  scattered one component at a time, so the full `(N, N, N, 3)` gradient / versor /
  parallel-field grids are never held in memory at once. It is now used by the
  **default scipy CPU solver** and the **GPU solver** (via CuPy `ElementwiseKernel`
  twins), not only the opt-in pyfftw backend — lowering peak memory on the radial
  line of sight for every backend. Cross-implementation parity (numba vs numpy vs
  CuPy) is guarded by `tests/test_radial_kernels.py`.
- Benchmark: `bench_bao_reconstructor.py` gained `--smoother {jacobi,mcgs}`
  (multigrid smoother: Jacobi V-cycle or multicolor Gauss–Seidel) and
  `--fft {scipy,pyfftw}` (selects the CPU ifft FFT backend via `BAORECON_FFT`),
  and now warns when `--fft pyfftw` cannot take effect (multigrid / GPU).
- Benchmark: all CSVs gained a `vram_peak_mb` column — the CuPy memory-pool
  high-water mark (`total_bytes()`) on GPU, `0.0` on CPU / pyrecon — tracked once
  in the shared `bench_common.measure()` primitive.

### Changed
- `divergence_inplace` → `divergence_from_components` in
  `baorecon/solvers/fft/_common.py`: it now takes a `get_component(i)` callback so
  each gradient component can be synthesised lazily by the caller.
- `Mesh` stores `boxsize` / `boxcentre` (and the derived `cell_size` / `min_corner`)
  at the mesh's working precision (`dtype`) instead of pinning them to float32, so a
  float64 mesh keeps float64 geometry. The default float32 mode is unchanged, and
  `LocalLOS` still exposes a float32 `cell_size` so the on-the-fly radial versor
  matches the cached versor grid cell for cell in float32.
- Mass assignment / read-out now handle the non-periodic (`pbc=False`) box edge
  uniformly by **clamping** out-of-range stencil cells to the nearest boundary cell
  (mass-conserving) across every scheme (NGP / CIC / TSC), the serial and parallel
  CPU kernels, and the GPU kernels. Previously the parallel CPU CIC/TSC kernels and
  `tsc_read` *dropped* those contributions and the GPU kernels ignored `pbc` and
  always wrapped, so `pbc=False` results near the box edge change slightly: mass is
  now conserved and paint/read stay mutual adjoints at the boundary, identically on
  CPU and GPU.

### Fixed
- CPU mass assignment / read-out are now type-neutral instead of forcing float32:
  the interface allocates the grid at the mesh's working precision and casts
  positions / weights to match, so a `dtype=float64` run is honoured end-to-end
  rather than silently downcast during painting (the accumulation happened in
  float32 even when the surrounding pipeline was float64). The GPU path stays
  float32 by design.
- The iterative FFT (iFFT / Burden) CPU solver honours the working precision: the
  wavevectors (scipy and pyfftw paths) and the pyfftw in-place buffers / outputs now
  follow the delta dtype (float32/complex64 or float64/complex128), so a float64
  reconstruction stays float64 through the solver instead of round-tripping through
  float32. `prepare_k_components` also accepts a `numpy.dtype` instance, not only a
  type. (The radial `LocalLOS` versor geometry remains float32.)
- `tsc_assign_serial` silently ignored its `pbc` argument and always wrapped
  periodically; it now honours `pbc` (periodic wrap when true, boundary clamp when
  false), matching the other kernels and `tsc_read`.
- `cic_assign_serial` and `cic_read` used truncation (`int()`) for the cell index,
  which produced negative CIC weights for negative positions under PBC; they now use
  `floor`. Not reachable through the pipeline (positions are pre-wrapped to
  `[0, boxsize)`), but wrong for direct `assign` / `readout` calls.
- GPU mass assignment / read-out kernels now honour `pbc`. They previously took no
  `pbc` argument and **always wrapped periodically**, so a `device="gpu", pbc=False`
  run wrapped box-edge mass to the far side instead of clamping (diverging from the
  CPU kernels). The four `numba.cuda` kernels now thread `pbc` (wrap when true,
  boundary clamp when false) and use `floor` for the CIC cell index, matching
  `baorecon.mas.cpu`. `tests/test_density_manager.py` is parametrized over
  `pbc ∈ {True, False}` on both backends.
- Benchmark: the `bench_bao_reconstructor.py` `smoother` argument was passed as a
  bare kwarg that `BAOReconstructor(**kwargs)` silently swallowed and never reached
  the solver; it is now threaded through `solver_args`. GPU VRAM tracking also
  called a non-existent `MemoryPool.max_bytes()` (crashing the GPU worker) and
  stored the result in a column `save_csv` dropped; both are resolved.

## [0.4.0] - 2026-07-03

### Added
- Pluggable catalog I/O backends with a Parquet backend alongside FITS; the
  compute layer only ever sees NumPy arrays, decoupled from the on-disk format.
- Configurable working precision via `reconstruction.dtype` (default `float32`,
  `float64` to opt into double precision), propagated end-to-end from catalog
  load through reconstruction to the saved coordinate/displacement columns.
- `keep_cols` column pruning so only the columns the pipeline needs (plus any
  explicitly kept) are read; FITS column-subset reads use `fitsio` when
  available, otherwise prune in memory.

### Changed
- Catalogs are downcast to the working precision on load, and positions are held
  at that precision throughout the pipeline; the coordinate helpers now preserve
  their input dtype rather than forcing `float32`.
- Substantially reduced pipeline memory footprint: raw RA/DEC/z are released
  after coordinate conversion, and `run()` releases the heavy arrays
  progressively — potential/displacement grids are written and freed one at a
  time, and catalogues are written one tracer at a time with their position
  arrays dropped immediately after (on GPU the freed CuPy buffers are returned
  to the device memory pool).

### Fixed
- `bench_pipeline_class` reported roughly double the true total memory because it
  reused a previous pipeline allocation.
- `resolve_format` now raises clear errors for an unknown format or extension.

[Unreleased]: https://github.com/EdoardoMaragliano/baorecon/compare/v0.10.0...HEAD
[0.10.0]: https://github.com/EdoardoMaragliano/baorecon/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/EdoardoMaragliano/baorecon/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/EdoardoMaragliano/baorecon/compare/v0.7.0...v0.8.1
[0.7.0]: https://github.com/EdoardoMaragliano/baorecon/releases/tag/v0.7.0
[0.6.0]: https://github.com/EdoardoMaragliano/baorecon/releases/tag/v0.6.0
[0.5.0]: https://github.com/EdoardoMaragliano/baorecon/releases/tag/v0.5.0
[0.4.0]: https://github.com/EdoardoMaragliano/baorecon/releases/tag/v0.4.0
