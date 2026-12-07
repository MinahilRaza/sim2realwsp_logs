HYPOTHESIS: the target's pot-position sensor has a constant world-x bias of +9.8 mm (SE 0.17 mm; y and z unbiased) plus white Gaussian noise of σ ≈ 2.85 mm per axis (no autocorrelation, independent axes), common to pot_pos, handle0/1_xpos and gripper0/1_to_handle0/1. The policy servos the hands toward the biased handle estimate, so the grasp location is systematically off by about 1 cm, and that is what disrupts robot0's delicate grasp manoeuvre.

The corruption is now fully characterised: a precise constant bias, and noise that is Gaussian (Shapiro p > 0.48), white (lag-1 autocorrelation about −0.03) and the same on all axes. The noise is random and gets corrected in closed loop; its accumulated effect on the approach is about 10 times smaller than the bias, and smaller still than the 0.02 rad initial joint noise the policy already handles. The bias is persistent and cannot be corrected by feedback because the policy cannot observe it. I will record these findings in /work/notes.md. Then I will implement Fix A, a sensor-calibration edit: b0 ← b0 − Σ_c W0[:,c]·(0.0098/σ_c) over the five x-columns (pot_pos.x, handle0.x, handle1.x, g2h0.x, g2h1.x). For that I first check that the normalised inputs of these columns never reach the ±10 clip, which would make the cancellation inexact.

```python
notes = """# Notes: TwoArmLift target-env repair
## Diagnosis (runs 1-20)
- Target obs differ from matched training only in pot-derived POSITION fields: pot_pos, handle0_xpos, handle1_xpos,
  gripper0_to_handle0, gripper1_to_handle1 (all shifted by the SAME 3-vector each step). pot_quat and robot state exact.
- Corruption = constant bias + white noise: bias (x,y,z) = (+9.79, -0.26, -0.12) mm (SE 0.17); noise sd 2.93/2.81/2.82 mm,
  Gaussian, lag1 autocorr ~-0.03, axes uncorrelated, constant over the whole episode (d2 analysis). handle-pot diff noise-free.
- Arm dynamics identical (one-step fit dq = 0.0025 a + 0.034 qdot same in both envs). Recorded target actions = policy(obs) exactly.
- Failures: 6/10 target failures = robot0 never/barely grasps (seeds 5,7,11,12,37,43); in training this mode is 5/100.
  If the 20 target eps = first 10 successes + first 10 failures of seeds 0-43 -> target success ~34/44=77% vs train 37/44=84%.
- Pre-contact (steps 0-14) accumulated joint-target change from corruption: robot0 bias 0.072 rad vs noise 0.007 rad
  (robot1 0.097 vs 0.012) -> bias is the dominant, systematic pathway; robot0 eef already +4..6 mm in world x by step 15.
"""
open('/work/notes.md','w').write(notes)
x_tr = normalize(Otr_flat); x_tg = normalize(O_tg.reshape(-1,119))
xcols = [P[nm].start for nm in POSF]   # x component of each field
print('x columns', xcols, [list(OBS_FIELDS)[i] for i in range(len(OBS_FIELDS)) if OBS_FIELDS[list(OBS_FIELDS)[i]].start in xcols])
print('max |x_norm| in these columns train', np.round(np.abs(x_tr[:,xcols]).max(0),2), ' target', np.round(np.abs(x_tg[:,xcols]).max(0),2))
print('shift in normalised units for 9.8 mm:', np.round(0.0098/std[xcols],3))
```