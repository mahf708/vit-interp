# The deeper task (consolidated rewrite of "more interpretability and analysis for v10")

Do not rerun the v8 studies on v10: that rerun exists and is ~identical to v8 (v10's heads correlate 1.00 with v8's; the
weights moved 1-3%), and what makes v10 different (state dissipation, filters, correctors) is outside the hooks. Instead
answer two questions, each against external evidence, with predictions written down first (docs/v10_deep_preregistration.md).
2010 is a development set only; every number gets n, an interval and a control; say what failed.

A. Is the Rossby law the right referee, and what wave propagation does E3SM actually do?
  1. From the raw 6-hourly netCDF of never-used years (1951-1979), estimate E3SM's 6-h complex propagator per zonal
     wavenumber (regress a(t+6h) on a(t), exege's band projection) at 30/45/60 N/S, with bootstrap intervals by year;
     the same for v10's one-step predictions from the same states. Report phase and amplitude errors.
  2. Explain why eq. 10 fails (M = -339 v8, -304 v10) while the correlation score gives 0.83: steering level, l^2, the
     unbalanced planted wave. Give exege a law whose expectation is E3SM's measured propagator.
  3. Only then localize, with >= 32 held-out states, resample-ablation controls, bootstrap core edges, path patching into
     Q/K/V, and circuit size against random circuits; say plainly if the behaviour is not sparse.
  4. Specify (and if feasible run) the minimal E3SM twin experiment from an eam.i state with the same planted wave.

B. What is v10's instability, as an operator, and what does the dissipation do to it?
  1. Arnoldi (scipy eigs + torch.func.jvp) on the tangent-linear closed-loop step (network + seam filter + correctors,
     jitter cycle; with and without the dissipation) restricted to the ripple band, about several base states; leading
     eigenvalues and modes; singular vectors for transient (non-normal) growth.
  2. Predict the ripple's e-folding time, period and T/U/V structure and the minimum stabilizing eps; check against the
     free runs and new screens.
  3. Attribute the leading mode to components by clamping their response inside the JVP; compare v8, v10, v10-net.

Deliverables: one coherent mechanistic account, a growth-and-coupling figure, a causal-intervention table, the
pre-registered predictions with pass/fail, and what the evidence does and does not support.
