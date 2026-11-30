# v10, deeper: pre-registered predictions (written 2026-11-30, before the tests that check them)

Consolidated from four read-only answers (Fable 5.2, GPT-6.2, Gemini 4, Claude) to the user's "deeper, not bigger" request.
Rewritten task (consolidated prompt) is in docs/v10_deep_task.md. Every prediction below is stated before the
measurement; the commit time of this file is the timestamp. Results are appended, not edited in.

## B. The instability as an operator (closed-loop tangent-linear step)

Reference numbers already measured (free runs, 2000-2007, seed 0; ripple = V_3 power at meridional period 2.6-3.05 rows):
v9-fix +1.09 /yr in log power, i.e. amplitude growth +3.7e-4 per 6-h step; v8 +1.22 (+4.2e-4); v9-fix + top damping
+0.93 (+3.2e-4); state dissipation eps 0.002 / 0.005 / 0.02: +0.04 / 0.00 / -0.01.

- P1. The leading eigenvalue of v9-fix's closed-loop tangent-linear step (network + seam filter + correctors, the 16-step
  jitter cycle, no dissipation), restricted to the ripple band, gives growth per step in [1.9e-4, 7.4e-4] (the free-run
  value within a factor 2); its mode has meridional period 2.7-2.9 rows and V carries the largest share of its
  (std-normalized) energy.
- P2. With eps = 0.02 the same eigenvalue is below 1 (decay per step at least 5e-3).
- P3. The dissipation lowers that growth by ~0.42*eps per step, so the minimum stabilizing eps is ~9e-4 (in [4e-4, 2e-3]).
  New 8-year screens: eps 0.0005 still grows (log-power slope >= +0.3/yr); eps 0.001 is near neutral (|slope| < 0.3).
- P4. v10-net's (ripple-loss fine-tune) leading band eigenvalue is still > 1, growth ~0.65x v9-fix's (within a factor 2),
  with a larger T share than v9-fix's mode.
- P5. Clamping the layer-0 or layer-1 MLP's response (activation patching with the base state's value) removes more than
  half of the leading mode's growth; clamping a random equal-size set of horizontal heads removes less than a quarter.

## A. Wave propagation: E3SM's own propagator vs the Rossby law vs v10

- PA1. On never-used years (1955-1975), E3SM's natural-wave 6-h propagator at 45N (V_3, zonal wavenumbers 3-10, the
  exege band projection) has an intrinsic angular frequency that differs from the configured Rossby-Haurwitz law by more
  than a factor 2 for most wavenumbers (the law is the wrong referee as configured).
- PA2. v10's one-step propagator from the same E3SM states matches E3SM's: phase rate within 20% and amplitude ratio
  within 0.9-1.1 for s = 3-10 at 45N and 45S.
- PA3. Planted-wave (exege LAWFUL) and natural-wave propagators of v10 differ: the planted 3-level wave is unbalanced and
  partly adjusts away, so its phase rate is biased relative to the natural-wave value.
