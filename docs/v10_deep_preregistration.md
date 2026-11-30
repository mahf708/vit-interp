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

---
## Results (appended 2026-11-30; predictions above unchanged)

**PA1 — PASS.** Never-used years 1955, 1960, 1963, 1965, 1970, 1975 (8,754 6-hourly pairs per model;
scripts/propagator.py; V at level 3, exege band projection, monthly-mean anomalies). E3SM's intrinsic angular frequency
is 2.5-3.2x the configured Rossby-Haurwitz law's at 45N for s = 3-10 (2.9-4.3x at 45S, 1.9-2.3x at 30N, 2.2-3.3x at
60N). Not a uniform scale error: at level 5 the ratio falls from 1.5 (s = 3) to 0.1 (s = 10).

**PA2 — PASS.** v10's one-step propagator from the same E3SM states matches E3SM's: mean |delta omega| 0.006-0.012
rad/day (1-2.5% relative; allowed 20%) at 30/45/60N, 45S, levels 2/3/5, against E3SM's own year-to-year spread of
0.04-0.07 rad/day; 6-h amplitude ratio 0.990-1.007 (allowed 0.9-1.1). v8: 0.008-0.015 rad/day (v10 slightly closer).

**PA3 — PASS.** At 45N, level 3: the LAWFUL planted wave's intrinsic frequency in v10 is -2.00/-2.08/-1.97 rad/day for
s = 3/4/5 against the natural-wave value -1.12/-1.34/-1.41 (E3SM -1.12/-1.36/-1.42) and the law's -0.45/-0.52/-0.54;
the planted error flips sign at s >= 10 (-1.42 vs -1.53). The LAWFUL measurement on this model is dominated by the
unbalanced 3-level plant's adjustment, not by the model's wave dynamics.

**P2 — PASS.** eps = 0.02: leading band mode decays at -6.36e-3 per step (+-5e-6; 150 cycles; allowed <= -5e-3).

**P3 — PASS (free runs).** 8-year screens: eps 0.0005 grows (+0.51 /yr log power; predicted >= +0.3); eps 0.001 near
neutral (+0.12; predicted |slope| < 0.3). Operator: at 300 matched cycles growth falls by 0.39 per unit eps (predicted
0.42), and the eps = 0 rate (continued, below) puts eps* at ~8e-4 (predicted 9e-4, window 4e-4-2e-3).

**P4 — PASS (provisional, matched 300 cycles).** v10-net's leading band mode still grows (+6.8e-5/step at cycle 300
vs v10 +1.5e-4: ratio 0.45, predicted 0.65 within 2x), with a larger T share (0.17 vs 0.13) and smaller V share
(0.46 vs 0.61). v8 grows fastest (+2.0e-4), reproducing the free-run ordering v8 > v10 > v10-net.

**P1 — structure PASS; rate being finalized.** 300 cycles (Floquet, 2010-01-01 base): V carries 61% of the mode's
energy, meridional period 2.78 rows; per-cycle growth still rising (1.5e-4 at cycle 300). Continued from that vector,
+3.1e-4/step at cycle 126 of 600 with V share 0.84 (predicted window 1.9e-4-7.4e-4; free runs 3.7e-4). The advancing
(finite-time Lyapunov) variant, 85 cycles from a random start, reached only 1.8e-5: not converged; not a test.

**P1 — PASS (final).** Continued to 900 cycles (Floquet about 2010-01-01..05): the leading band mode grows at
+4.5e-4 per step (last cycle 4.63e-4; predicted window 1.9e-4-7.4e-4; free runs 3.7e-4, i.e. within 25%). Structure:
99% of its (std-normalized) energy in V, meridional period 2.82 rows, mean zonal wavenumber 22 — the free-run ripple
(period 2.8, zonal wavenumbers 18-30).

**P5 — PASS.** Matched 300 cycles from the same start (baseline +1.50e-4/step at the last cycle): clamping the layer-0
MLP's response gives +1.1e-6 (-99%), the layer-1 MLP +2.5e-5 (-83%); the random control (horizontal heads L3H0 + L5H2)
+1.50e-4 (0%: the clamp applies, but these heads barely respond to the band — per-cycle log growth differs by <2e-5).
Not predicted, consistent with the one-step ablation: clamping head L6H1 raises the growth to +2.9e-4 (+93%) — L6H1
damps the ripple.

**Replication across checkpoints (not pre-registered).** The held-out propagator test repeated for v8 and v10-net:
mean phase-rate error over all bands, s = 3-10: v10 0.0079, v8 0.0095, v10-net 0.0085 rad/day.

**A3 localization (not pre-registered; the task asked to say plainly if the behaviour is not sparse).** Resample
ablation of each of 56 components, propagator on 730 held-out pairs (1965, 1975): the increase of the phase-rate error
correlates 0.92 with the increase of the one-step V_3 error. Wave propagation is distributed, not a sparse circuit.
Above the damage trend: L0 MLP (+3.6 sd), L7H2, L6H1, L6H0, L6H4, L6H5 — the L0 MLP and L6H1 being the components that
drive and damp the ripple.
