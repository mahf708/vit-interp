# E3SM twin of the planted-wave experiments (ready to run on Chrysalis; blocked from Swing by Duo MFA)

Why: the emulator's wave and adjustment probes are compared with textbook theory; the external referee is E3SM's own
response to the same perturbation. This runs EAMv3 (the existing, built F2010 case `n.v3.LR.F2010`) three times from
the same 1943-01-01 state: control, +plant, -plant. Half the difference (+ minus -) is E3SM's linear response.

Perturbed initial conditions (written by `scripts/e3sm_twin.py`, exege's barotropic Rossby plant, s = 6 at 45N,
5 m/s peak V, on EAM levels within 139-590 hPa = emulator levels 2-4, plus the geostrophic PS):
- /lcrc/globalscratch/ac.ngmahfouz/vit-interp/runs/v10-deep/e3sm-twin/v3.LR.historical_0101.aigo.eam.i.1943-01-01-00000.plus_s6_phi45_amp5.nc
- /lcrc/globalscratch/ac.ngmahfouz/vit-interp/runs/v10-deep/e3sm-twin/v3.LR.historical_0101.aigo.eam.i.1943-01-01-00000.minus_s6_phi45_amp5.nc
- control: /lcrc/group/e3sm/ac.ngmahfouz/E3SMv3/v3.LR.historical_0101.aigo/run/v3.LR.historical_0101.aigo.eam.i.1943-01-01-00000.nc

On Chrysalis (three clones of the built case, keeping its executable):

```bash
cd /lcrc/group/e3sm/ac.ngmahfouz/E3SMv3/n.v3.LR.F2010/case_scripts
for t in ctl plus minus; do
  ../code/cime/scripts/create_clone --case /lcrc/group/e3sm/ac.ngmahfouz/E3SMv3/twin-$t --clone . --keepexe
  cd /lcrc/group/e3sm/ac.ngmahfouz/E3SMv3/twin-$t
  ./xmlchange RUN_STARTDATE=1943-01-01,STOP_OPTION=ndays,STOP_N=5,REST_OPTION=never,DOUT_S=FALSE
  ic=/lcrc/group/e3sm/ac.ngmahfouz/E3SMv3/v3.LR.historical_0101.aigo/run/v3.LR.historical_0101.aigo.eam.i.1943-01-01-00000.nc
  [ $t = plus ]  && ic=/lcrc/globalscratch/ac.ngmahfouz/vit-interp/runs/v10-deep/e3sm-twin/v3.LR.historical_0101.aigo.eam.i.1943-01-01-00000.plus_s6_phi45_amp5.nc
  [ $t = minus ] && ic=/lcrc/globalscratch/ac.ngmahfouz/vit-interp/runs/v10-deep/e3sm-twin/v3.LR.historical_0101.aigo.eam.i.1943-01-01-00000.minus_s6_phi45_amp5.nc
  cat > user_nl_eam <<NL
 ncdata = '$ic'
 nhtfrq = -6
 mfilt = 40
 fincl1 = 'U:I','V:I','T:I','PS:I','Q:I'
 avgflag_pertape = 'I'
NL
  ./case.setup --reset && ./case.submit
  cd -
done
```

Then (on Swing): regrid the three h0 files to the 1-degree grid (ncremap with the ne30pg2 -> 180x360 map used for the
training data), pressure-weight onto the emulator's 8 layers (the ACE interfaces in data-v2/meta.json), and compare
(plus - minus)/2 at 6 h, 1, 2 and 5 days with the emulator's paired response to the same plant (scripts/emergent.py
style, LAWFUL's Rossby observable from exege). The emulator cannot start from this exact 1943 state (it is not in the
ACE data), so compare against its paired responses over January states of the never-used years (1955-1975): the
linear response to a plant depends weakly on the base state, and the spread over states gives the interval.
Pre-registered expectation (docs/v10_deep_preregistration.md, PA-series): E3SM's planted-wave phase rate follows its
natural-wave propagator (scripts/propagator.py), not the configured Rossby law.
