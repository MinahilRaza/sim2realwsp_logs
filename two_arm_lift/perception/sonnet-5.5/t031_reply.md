HYPOTHESIS: the target's pot-position sensor adds a constant +9.8 mm world-x bias plus σ ≈ 2.85 mm white noise to the five pot-derived position fields. The policy servos the hands toward the biased handle estimate, mainly through the gripper-to-handle inputs, so both hands drift about +1 cm in x and robot0's fragile grasp fails more often. Fix A (b0 calibration) cancels this exactly.

The pathway analysis localises the bias effect. It enters mainly through each robot's own gripper-to-handle input (g2h0 x → robot0 output shift 0.039; g2h1 x → robot1 0.051), secondarily through pot_pos x (0.010–0.014), and only weakly through the absolute handle positions (about 0.003). That is the signature of a hand-to-handle servo reading a biased error signal. Calibrating only the g2h inputs leaves a residual systematic deviation of about 0.01, so the full five-field calibration (residual 0.0004) is the right edit. I will update notes.md with all comparisons. I will also verify that the saved edit on disk is exactly Fix A (only b0 changed, other tensors original) and that the policy loaded from current weights reproduces the expected equivalence on target and training data.

```python
Wcur = current_weights()
print('edited tensors', edited())
for k in NAMES: print(k, 'max |cur - orig|', float(np.abs(Wcur[k]-W_orig[k]).max()), ' max|cur - WA|', float(np.abs(Wcur[k]-WA[k]).max()))
notes += """
## Fix A (SAVED, best so far; copy in /work/best_1): sensor-calibration edit of b0 (input-side, cause-level)
- b0_new = b0 - W0[:, xcols] @ (0.0098 / sigma_xcols), xcols = x-components of pot_pos(0), handle0(7), handle1(10), g2h0(13), g2h1(16).
- Exact: edited(obs) == orig(obs - bias) on all target obs (max err 1e-7); no clipping binds (max |x| 6.8 < 10).
- Synthetic target obs (train traj + bias + N(0,2.85mm) common noise): systematic action dev per phase orig 0.031-0.040 -> fixA 0.0003-0.0005;
  RMS 0.067 -> 0.034. Noise alone: 0 gripper sign flips, arm |da|>0.2 in <0.5% steps -> noise benign.
- Recorded target states steps 5-30: cos(action dev, joint drift) orig +0.19/+0.13 (reinforcing) -> fixA -0.22/-0.32 (restoring, 69-77%).
- Mechanism: eef (target - twin) drifts +x: robot0 +1.2..+7.4 mm, robot1 +1.3..+8.2 mm over steps 5-35; y/z small.
- Pathways of bias effect: g2h0.x -> robot0 (0.039), g2h1.x -> robot1 (0.051), pot_pos.x 0.01-0.014, handles 0.003.
- Training env cost (reported only): systematic dev 0.031-0.040 (mirror image of the original target problem).
## Alternatives compared
- Fix B: output-side b2 -= mean bias-induced output shift: residual sys dev 0.0125/0.0097/0.0026 (state-dependent), restoring cos -0.14/-0.24. Worse.
- Partial A (g2h fields only): residual 0.009-0.011. Worse.
- Fix A miscalibrated +-30% (6.9/12.7 mm): residual ~0.01 -> graceful.
- Robot0-no-grasp mode also exists in training (5/100, all |pot y|>=24mm); 5/6 target robot0 failures have |y|>=22mm -> bias tips a fragile region.
"""
open('/work/notes.md','w').write(notes)
```