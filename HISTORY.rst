=======
History
=======

Unreleased
----------

* Added adiabatic fewest-switches surface hopping with ``pyqed.namd.FSSH``.
  The molecular ``SACASSCFScanner`` defaults to translation-corrected
  couplings (``nac_gauge="etfs"``) for both electronic propagation and
  momentum rescaling. Use ``nac_gauge="full"`` for full wavefunction
  derivative couplings.
* Added two- and three-state augmented surface hopping
  (``decoherence="afssh"``) and the optional Shenvi parallel-momentum
  electronic phase (``electronic_phase="shenvi"``) for ordinary FSSH,
  energy-based decoherence and A-FSSH. Added Subotnik's three-state Model X,
  batched electronic propagators and faster transport of augmented moments.
  FSSH benchmark drivers are in ``benchmarks/fssh/``. Benchmark and plotting
  commands take an explicit data or output path.
* ``MCSCFZVector.from_second_order_driver`` now defaults to
  ``symmetrize=False``. It builds the nonsymmetric Jacobian of the SA-CASSCF
  orbital gradient and CI residuals. Passing ``symmetrize=True`` raises
  ``ValueError``. Callers should omit the argument or pass ``False``.
  Gradients and derivative couplings use the transpose of this Jacobian.
* Corrected ``LegendreDVR.t()`` to use the positive-semidefinite derivative
  quadratic form, rather than symmetrizing the squared cardinal derivative.
  Its flat-coordinate convention is now explicitly documented as natural
  Neumann boundaries. This changes previously incorrect kinetic energies;
  it does not supply the angular rotor metric or hard-wall boundaries.
  The grid, basis and momentum operator (including triatomic callers) are
  unchanged.
* Removed a stale ``LegendreDVR`` potential placeholder that shadowed the
  inherited ``v(V)`` method and broke ``h(V)`` and ``run(V)``.

0.3.0 (2026-09-02)
------------------

* Ship compiled qchem wheels for CPython 3.10--3.13 on Linux, macOS, and
  Windows.
* Build the production qchem accelerators by default for source installs while
  retaining an explicit Python reference-kernel mode for debugging.
* Reject silent fallback from production integral paths to slow Python kernels
  and add ``python -m pyqed.qchem.check_install`` for installation checks.
* Build, test, and publish the platform wheels and source distribution through
  the tagged-release workflow.

0.2.0 (2026-07-11)
------------------

* Reorganized the documentation around installation, a tested quickstart,
  task-oriented guides, examples, API entry points, benchmarks, citation, and
  development.
* Added project governance, support, security, contribution, citation, and
  benchmark-reporting guidance.
* Modernized packaging for Python 3.10--3.13 with a single version source,
  declared dependency groups, portable pure-Python wheels, and opt-in native
  accelerators.
* Added clean-install, quickstart, documentation, native-extension, and tagged
  PyPI release workflows.
* Added a reproducible H2/STO-3G RHF comparison against PySCF, with a
  machine-readable manifest and narrow validation claim.

0.1.0 (2018-08-11)
------------------

* First release on PyPI.
