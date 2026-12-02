Fewest-switches surface hopping
===============================

``pyqed.namd.FSSH`` propagates classical nuclei on one active adiabatic surface
per trajectory and complex amplitudes on all retained electronic states. It
implements the switching rules of J. C. Tully, *J. Chem. Phys.* **93**, 1061
(1990), in atomic units. The nuclear integrator is velocity Verlet and the
electronic integrator is a unitary midpoint exponential. The original paper
used fourth-order Runge–Kutta–Gill. `Tully's paper <https://doi.org/10.1063/1.459170>`_

Electronic data and trajectory outputs
--------------------------------------

Supply a callable ``nac_driver(R)`` or an object with ``as_scanner()`` returning
such a callable. Each geometry must yield ``(energy, grad, nac)``. For ``S``
states and ``D`` Cartesian coordinates the shapes are ``(S,)``, ``(S,D)`` and
``(S,S,D)``. A molecular input of shape ``(natom,3)`` is passed to the scanner
in that shape. The final coordinate axes of gradients and NACs can also retain
``(natom,3)``. Gradients are positive energy derivatives. For a real basis
the spatial derivative coupling is antisymmetric in its state indices,

.. math::

   d_{ij,\alpha}=\langle\phi_i(R)|\partial_{R_\alpha}\phi_j(R)\rangle,
   \qquad H_{ij}^{\mathrm{eff}}=E_i\delta_{ij}-i\dot R\cdot d_{ij}.

The provider supplies consistent state labels and phases across geometries,
energy gradients, and full spatial NACs for its electronic structure model.
A coupling projected onto the velocity only supplies one component of a
multidimensional rescaling direction. The native PyQED TDDFT driver in this
checkout returns zero spatial NACs. An analytically coupled model or a
validated molecular scanner with nonzero couplings can produce hops.

.. code-block:: python

   from pyqed.models.tully import ScatteringModel
   from pyqed.namd import FSSH

   model = ScatteringModel("simple")
   sim = FSSH(model, mass=model.mass).run(
       [-10.0], [20.0], state=0, dt=0.5, nt=5000, seed=7, nout=20,
       stop=lambda x, p, a: abs(x[:, 0]) >= 10,
   )
   print(sim.active[0], sim.c[0], sim.energy[0], sim.accepted[0])

``run_batch`` takes initial positions and momenta with a leading trajectory
axis. A vectorized ``evaluate_batch`` can return all three arrays with that
same leading axis. A stateless callable also works. Supply a list of
independent drivers for molecular scanners that remember the last geometry,
orbitals, or state-tracking information. Scalar or per-coordinate masses are
supported. For molecular coordinate arrays one can also pass one mass per
atom. ``state`` initializes the active indices and optional ``c0`` gives complex
electronic amplitudes.

A call to ``run_batch`` takes one hop draw per live trajectory at each step,
in the order of the live trajectories. A-FSSH uses a separate random stream
for the inactive-state collapse draws. With the same seed, changing the batch
size or order, or when trajectories stop, can assign different draws to a
given trajectory. This also occurs in small batches using the same numerical
propagator. To sample independent batches, pass one child of
``numpy.random.SeedSequence(seed).spawn(n_batches)`` to each call. To replay
individual trajectories across different groupings, use ``run`` with a
fixed seed assigned to each trajectory.

The result is the solver itself. ``x``, ``p``, ``active``, ``c``, ``energy``,
``time`` and event counts carry a trajectory axis even for a single trajectory.
``finished`` records which trajectories met ``stop`` or, for fixed-duration
runs, reached the final time. ``nout`` records selected snapshots in ``history``.
Compare active fractions with the mean of the squared electronic amplitudes
as two distinct observables.

Propagation and decoherence
---------------------------

Each nuclear step uses the gradient of the active surface. The electronic
Hamiltonian uses endpoint averages and the half-step velocity. The target
probabilities are the positive parts of integrated outward pair currents
divided by the initial active-state population. With two states the frozen
Hamiltonian gives an analytic current integral. For more states the code uses
midpoint quadrature. A single uniform draw selects a target or no hop. If the
sum exceeds one at finite timestep, probabilities are scaled proportionally.
``limited`` counts overshoots above numerical roundoff and can be checked when
reducing the step. ``max_energy_error`` tracks total-energy drift per trajectory.

For two states the traceless part of the Hamiltonian generates a closed-form
rotation. The half-step rotation also gives the full step and the integrated
current through the double-angle identities. For larger electronic spaces,
a large batch can share a diagonalization across exactly identical midpoint
Hamiltonians within a step. Equality covers the energies and velocity couplings
of the entire matrix. Each trajectory propagates its own amplitudes, active
state, auxiliary moments and stochastic events.

The native analytic three-state Model X also shares an electronic-structure
evaluation when several trajectories have bit-identical nuclear coordinates
in the same batch. Its energy, gradient and signed NAC are determined by that
coordinate and the model's fixed gauge anchor. The comparison uses exact
floating-point coordinates, so adjacent representable positions are evaluated
independently. This optimization is local to the analytic Model X provider.

For ordinary FSSH or EDC with at least 256 three-state matrices after this
reuse, the half-step exponential has a fast path. Let :math:`X=(H-\mathrm{tr}(H)I/3)\Delta t/2`
in atomic units. When every :math:`\lVert X\rVert_\infty\leq0.2`, PyQED
evaluates the degree-12 Taylor series of :math:`\exp(-iX)` and restores the
common phase. The three-state characteristic equation reduces the polynomial
to a combination of :math:`I,X,X^2`. Its truncation remainder is below
:math:`e^{0.2}0.2^{13}/13!<1.7\times10^{-19}`. Other batches use Hermitian
diagonalization. Three-state A-FSSH retains its spectral propagators at all
batch sizes. Its packet-removal rules inspect even very small populations,
and differences at floating-point precision can change individual stochastic
histories after a projection.

For a proposed hop, choose the smaller momentum change solving

.. math::

   P'=P+\gamma d_{ab},\qquad
   \sum_\alpha \frac{P_\alpha'^2-P_\alpha^2}{2M_\alpha}=-(E_b-E_a).

The momentum increment is parallel to :math:`d_{ab}` and the velocity increment
is parallel to :math:`M^{-1}d_{ab}`. A forbidden uphill hop leaves
the trajectory on the original surface with its original momentum. The
default electronic amplitudes remain continuous through a switch. These
equations assume real adiabatic states, Cartesian kinetic energy and vector-valued
spatial couplings. Complex spin–orbit couplings, overlap-only propagation
and Berry forces require additional theory.

``FSSH(driver, mass, decoherence="edc", edc_parameter=0.1)`` enables the
energy-based decoherence prescription of Granucci and Persico, *J. Chem. Phys.*
**126**, 134114 (2007). Each inactive amplitude is damped by
:math:`\exp[-\Delta t |E_j-E_a|K/(K+C)]` where :math:`K` is the post-hop
nuclear kinetic energy and :math:`C` is in hartree. The active amplitude
recovers the remaining norm with its phase retained. The Tully reproduction
uses the default without decoherence. `Granucci and Persico <https://doi.org/10.1063/1.2715585>`_

Shenvi electronic phase
-----------------------

``electronic_phase="standard"`` propagates amplitudes with the usual energy
diagonal. Set ``electronic_phase="shenvi"`` in the constructor for the
parallel-momentum phase of Shenvi, Subotnik and Yang, *J. Chem. Phys.*
**135**, 024101 (2011). The phase choice works with either trajectory entry
point and each available decoherence setting. It uses the same physical
energies, gradients and spatial NACs already supplied by the driver.
`Original phase prescription, Eqs. 13–16 <https://doi.org/10.1063/1.3603447>`_
and `multidimensional form, Eqs. 15–17 <https://doi.org/10.1021/jp206557h>`_.

Let :math:`a` be the currently active surface, and use the nuclear half-step
momentum :math:`P` and endpoint-averaged energies :math:`E_j`. In atomic units,

.. math::

   K_a=\sum_\alpha P_\alpha^2/(2M_\alpha),\qquad
   K_j=K_a+E_a-E_j,\qquad
   P_j=P\sqrt{K_j/K_a}\quad (K_a>0,\ K_j\geq0).

Each real state momentum points along the active momentum. For a
classically inaccessible surface the original prescription sets :math:`P_j=0`.
The amplitude equation is

.. math::

   i\dot c_j=h_jc_j-i\sum_k\tau_{jk}c_k,\qquad
   h_j=-\sum_\alpha\frac{P_\alpha P_{j,\alpha}}{M_\alpha}
       =-2\sqrt{K_a}\sqrt{\max(0,K_j)},\qquad
   \tau_{jk}=\sum_\alpha\frac{P_\alpha}{M_\alpha}d_{jk,\alpha}.

At zero half-step speed both terms vanish. An energy-zero shift cancels in
:math:`K_j`. In a coupling-free region each amplitude accumulates the action
phase :math:`\int P_j\cdot dR`; its phase relative to another amplitude can
affect the next traversal of a coupling region. The shift in the entire
state vector's phase has no effect on populations. The nuclear force, the
NAC-parallel test of energy conservation at a hop, and the energy gap used by
EDC all use the physical surfaces. This phase is a semiclassical approximation.
The parallel assignment in multiple dimensions and the zero-momentum
prescription for inaccessible surfaces are assumptions of the method.

Two- and three-state augmented FSSH
-----------------------------------

Use ``FSSH(driver, mass, decoherence="afssh")`` with the same energies,
gradients and spatial NACs as the ordinary FSSH calculation. The default gives
the standard-phase, NAC-parallel column of J. E. Subotnik, *J. Phys. Chem. A*
**115**, 12083–12096 (2011). This version supports two or three real adiabatic
states and any number of Cartesian nuclear coordinates. In a molecular
calculation the input NAC convention (including an ETF approximation when
selected in the scanner) also applies to the approximate off-diagonal force.
`Multidimensional A-FSSH, Eqs. 4–5, 23–24 and Appendix A <https://doi.org/10.1021/jp206557h>`_

Each trajectory starts with zero Hermitian position and momentum moments for
each Cartesian coordinate. They evolve with the electronic Hamiltonian. The
position source is :math:`\delta P^\alpha/M_\alpha`. The momentum source is
:math:`\{\delta F^\alpha,\rho\}/2`, with :math:`\rho=cc^\dagger`,
:math:`F_{ii}=-\nabla E_i`, :math:`F_{ij}=(E_i-E_j)d_{ij}` and
:math:`\delta F=F-F_{aa}I` on active state :math:`a`. The finite-step
adaptation uses midpoint quadrature of the force source in the interaction
picture. With ``electronic_phase="shenvi"`` the source uses the corrected
midpoint amplitudes; the moment commutators retain the physical Hamiltonian
:math:`\mathrm{diag}(E)-i\tau` (steps 2b and 2c of the paper).
For the physical half-step unitary :math:`U`, the transported anticommutator
source is evaluated as :math:`(uv^\dagger+vu^\dagger)/2` with
:math:`u=U\delta F^\alpha c` and :math:`v=Uc`. This identity follows from
:math:`\rho=cc^\dagger` and Hermiticity of the force matrix.
All coordinates also share the same transport
:math:`M^\alpha_{ij}\leftarrow\sum_{kl}U_{ik}U^*_{jl}M^\alpha_{kl}`
for both moment matrices. When the number of coordinates is at least
:math:`S^2`, the solver forms that state-space rotation once per trajectory
and applies it to all coordinates together.

Define :math:`\Delta R_\alpha=\delta R^\alpha_{bb}-\delta R^\alpha_{aa}`,
and analogously :math:`\Delta P_\alpha` and :math:`\Delta F_\alpha`, where
:math:`b` is an inactive state. In atomic units its collapse probability
in one time step is :math:`\min(1,\Delta t\,\Gamma)` with

.. math::

   \Gamma = \sum_{\alpha:\,\Delta R_\alpha\Delta P_\alpha>0}
   \max\!\left(0,\frac{\Delta F_\alpha\Delta R_\alpha
                              - |F^\alpha_{ab}\Delta R_\alpha|}{2}\right).

The force threshold and separation test apply independently to each Cartesian
component. On an accepted hop, Eqs. 44–48 recenter each packet's diagonal
position moment on the new active surface. Each virtual momentum is adjusted
along the physical hopping NAC to enforce its own linearized energy balance.
A packet with no real momentum root is projected out before the stochastic
collapse test. A frustrated physical hop stays on the old surface.

For three states there are two independent random draws per step, one for
each inactive state. Either, both, or neither of the occupied inactive packets
can collapse. Each surviving amplitude is divided by
:math:`\sqrt{\sum_{j\,\mathrm{surviving}} |c_j|^2}`, preserving relative
phases and amplitude ratios while restoring unit norm. Eqs. 39–43 clear the
rows and columns of removed packets in both moment matrices. For each
surviving state :math:`j`, its diagonal position and momentum moments are
shifted by the active moments times :math:`\min(1, |c_j|^2/|c_a|^2)`.
The active moments then vanish, and
the off-diagonal moments between survivors are retained. In the two-state
limit a collapse leaves only the active amplitude and zero moments.

``sim.collapsed`` counts inactive packets removed per trajectory. Each state
removed by stochastic projection or by the virtual energy test after a hop
adds one. Two removals in one three-state step add two. A nonzero amplitude
with roundoff-scale population can contribute because the stochastic rate
depends on moment differences from the active state. Inspect the electronic
amplitudes to quantify population changes. Use ``sim.accepted`` and
``sim.frustrated`` for physical hop counts.

For a three-state driver at one geometry, the energies have shape ``(3,)``.
The gradients and derivative couplings have shapes ``(3, *geometry)`` and
``(3, 3, *geometry)``. For example, the Model X middle-state entrance channel
can be selected with zero-based ``state=1``:

.. code-block:: python

   from pyqed.models.tully import ScatteringModel
   from pyqed.namd import FSSH

   model = ScatteringModel("subotnikx")
   sim = FSSH(model, model.mass, decoherence="afssh").run(
       [-12.0], [7.0], state=1, seed=9011, dt=0.3, nt=100000,
       stop=lambda x, p, state: (abs(x[:, 0]) >= 12) & (x[:, 0] * p[:, 0] > 0),
   )

Reference calculations
----------------------

``examples/namd/tully_fssh_scattering.py`` produces the four scattering-channel
counts for each of Tully's three one-dimensional models. Model III uses
:math:`x_0=-18` bohr for asymptotic incidence. ``--extended-start``
repeats it from a specified finite launch position. The companion
``tully_scattering_reference.py`` independently solves the two-channel quantum
scattering problem by Numerov discretization with outgoing leads and Gaussian
momentum averaging. It plots the adiabatic surfaces, NACs, and FSSH and quantum
probabilities for the observables of Figs. 3–6. The quantum solver uses
stationary scattering in place of the original FFT propagation.

``ScatteringModel("subotnikx")`` implements Model X of Eq. 33, with three
electronic states, one nuclear coordinate and a mass of 2000 electron masses.
Its gradients and spatial NACs are obtained from the analytic derivative of
the diabatic Hamiltonian. Run ``benchmarks/fssh/check_afssh_model_x.py --output DIRECTORY``
to start trajectories in the middle adiabatic state at fixed incoming momentum
and record the six transmitted and reflected channel counts. The default
scan uses 2000 trajectories per method and momentum with a 0.3 a.u. step.
``benchmarks/fssh/plot_afssh_model_x.py --output DIRECTORY`` compares the four channels plotted in
Fig. 2 against digitized curves and an independent stationary quantum solution.
The benchmark tabulates the analytic electronic quantities on a 0.005-bohr
grid for repeated calls to the public dynamics driver.

For Fig. 3, pass ``--phase shenvi`` and a separate output directory to the
scattering script. Pass this directory to the plotting script with
``--figure 3 --output DIRECTORY``. Supply the standard-phase ``quantum.csv`` and
``scattering.csv`` with ``--quantum`` and ``--standard``, respectively.
The scattering regression at :math:`k=7` uses the native analytic
Model X and compares the lower-state reflection fraction with Fig. 2.

``examples/namd/fssh_subotnik_2d.py`` runs the two-nuclear-coordinate model of
J. E. Subotnik, *J. Phys. Chem. A* **115**, 12083 (2011), Eq. 35, for the
central incident Wigner packet in Fig. 7. It compares standard FSSH and EDC.
``benchmarks/fssh/check_afssh.py model --output DIRECTORY`` runs A-FSSH for the five incoming
positions in Table 1 and writes final activity counts, Wilson intervals in
the figure, and a central-packet position scatter. The last incoming packet
uses :math:`t=2650` a.u. as specified in footnote 44.
``benchmarks/fssh/check_afssh.py molecule --output DIRECTORY`` compares FSSH, EDC and A-FSSH
for the same initial H3+ geometry, momenta and paired hopping seeds. Both
commands accept ``--samples``, ``--output`` and ``--style``.
`Subotnik's article <https://doi.org/10.1021/jp206557h>`_

On-the-fly molecular SA-CASSCF
------------------------------

``pyqed.qchem.nac.sacasscf.SACASSCFScanner`` connects a converged PyQED
``SecondOrderCASSCF`` point to FSSH. The point builder takes Cartesian
coordinates in bohr. Supply real equally weighted adiabatic roots and dense
integrals. A fresh scanner returned by ``as_scanner()`` carries phase history
for one trajectory. At consecutive geometries it uses the diagonal signs of
the many-electron overlaps, keeping the surfaces in energy order. A step that
loses the root correspondence or reaches an unresolved degeneracy raises an
error. The time coupling uses the endpoint-averaged spatial NAC contracted
with the half-step velocity. Use smaller nuclear steps to resolve a rapidly
varying coupling near a crossing. For a stateful point builder, supply an independent builder for each
trajectory.

The energies include nuclear repulsion. A state's gradient contains its
explicit electronic derivative, the nuclear repulsion derivative and the
relaxation of the common SA orbitals. A dense orbital/CI adjoint solve uses
the analytic Cartesian derivatives of the SA stationarity equations. In the
orbital energy gradient both bra and ket vary with CI coefficients. The CI
stationarity rows use the weighted eigenvalue residual. This gives a
nonsymmetric Jacobian. The AO contraction with the full CI energy gradient
therefore takes half the CI multiplier of the residual-based adjoint.
`Stålring, Bernhardsson and Lindh <https://doi.org/10.1080/002689700110005642>`_
and `Fdez. Galván et al. <https://doi.org/10.1021/acs.jctc.6b00384>`_.

The scanner defaults to ``nac_gauge="etfs"``. It omits the moving-basis CSF
contribution and uses the resulting translation-corrected coupling for both
electronic propagation and momentum rescaling. With ``nac_gauge="full"`` the
scanner includes that contribution. Compare the full signed coupling with
central differences of phase-aligned, cross-geometry wavefunction overlaps.
The two gauges share the same energies and gradients. ETFs remove rigid
translation. Angular-momentum conservation for general molecular bases can
require additional rotational corrections.
`Athavale et al. <https://arxiv.org/abs/2308.14621>`_.

For example, the following run uses all nine Cartesian coordinates of three
protons. The electronic structure averages S0, S1 and S2 with equal weights
in a singlet CAS(2,3)/6-31G. FSSH retains S1 and S2, excluding the decay
channel to S0. Local active index 1
therefore starts the trajectory on molecular S2. Each new geometry gets a
fresh RHF and orbital-optimized SA-CASSCF calculation.

.. code-block:: python

   from examples.namd.h3plus_sacasscf_fssh import electronic_point, initial_conditions
   from pyqed.namd import FSSH
   from pyqed.qchem.nac.sacasscf import SACASSCFScanner
   from pyqed.units import proton_mass

   x, p = initial_conditions()
   scanner = SACASSCFScanner(electronic_point, state_ids=(1, 2))
   sim = FSSH(scanner, proton_mass).run(x, p, state=1, dt=0.5, nt=32, seed=7, nout=1)

From the checkout root with ``PYTHONPATH=.``, give the example an output
directory for its trajectory table, Cartesian arrays and figure. The molecular
test script can also write a nine-coordinate comparison of the gradients and
signed derivative couplings. The trajectory is a fixed-seed interface test
with singlet S1/S2 dynamics and no decoherence. An ensemble would be needed
for a population yield.

.. code-block:: console

   python examples/namd/h3plus_sacasscf_fssh.py --output ../fssh-results/h3plus
   python examples/namd/h3plus_sacasscf_fssh.py --nac-gauge full --output ../fssh-results/h3plus/full
   python tests/test_fssh_sacasscf.py --output ../fssh-results/h3plus/derivatives.csv
   python -m pytest -q tests/test_fssh.py tests/test_fssh_sacasscf.py

Running the response tests
--------------------------

The small NAC and Z-vector tests can run in an unbuilt checkout with the
Python reference integrals. With the native integral extensions installed,
they use the normal molecular integral backend. Install PySCF to include
the independent reference comparisons. The native CAS CI job installs
``.[test]``, builds the extensions and checks that both integral modules
and the PySCF NAC module load before running this suite.

.. code-block:: console

   python -m pytest -q tests/test_fssh.py tests/test_afssh.py tests/test_shenvi_phase.py tests/test_fssh_sacasscf.py tests/test_mcscf_nac.py tests/test_mcscf_zvector.py tests/test_casscf_ci_reuse.py::test_trial_sigma_cache_holds_only_current_integral_views

Choose output directories outside the checkout for trajectories, figures,
diagnostic tables and test logs. The regression tests recompute the
electronic data and scattering observables directly from their inputs.
