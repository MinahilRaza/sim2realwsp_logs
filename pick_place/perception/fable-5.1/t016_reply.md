HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation (milk_pos and the derived milk_to_eef_pos); the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so the hand descends ~2 cm off the true carton, knocks or pushes it, and the grasp fails or comes too late.

The joint-response coefficients, gripper response and lifted-carton geometry agree between environments, so the sensing bias (plus noise) is the only change. I now save Fix A: b0 absorbs the exact −(0.015, 0.015, 0)/std correction of milk_pos and the constant part of the gripper-frame correction of milk_to_eef_pos, and W0's four eef_quat columns get −W0[:,0:3]·diag(1/std_rel)·J·diag(std_q), i.e. the first layer now subtracts the estimated gripper-frame bias R(q)^T b (first-order in the quaternion) before the carton-position inputs reach the hidden units. This is an input-pathway edit that makes the policy's own computation account for the sensor offset; no learned behaviour is overridden. After saving I re-verify the saved weights reproduce the de-biased actions on target observations, write notes, and keep a copy in /work/best_1.

```python
import shutil, os
save_edit('W0', W_A['W0']); save_edit('b0', W_A['b0'])
print(edited())
Wc = current_weights()
A_chk = fwdc(Wc, Otg)
print('saved edit: mean|A - A_ref| on target obs', np.abs(A_chk-A_ref).mean(), ' (orig', np.abs(A_orig-A_ref).mean(),')')
print('W1,b1,W2,b2 unchanged:', all(np.array_equal(Wc[k], load_original(k)) for k in ['W1','b1','W2','b2']))
os.makedirs('/work/best_1', exist_ok=True)
for fn in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',fn), '/work/best_1/')
print(os.listdir('/work/best_1'))
np.savez('/work/fixA_params.npz', q0=q0, J=J, f0=f0, b=b)
notes = f"""# WSP notes — Franka PickPlace milk carton, target-env policy repair

## Diagnosis (runs 2-11, 15)
- Target env = training env + OBSERVATION perturbation of the carton position only:
  milk_pos (obs 7-9) reads true + (0.0150, 0.0149, -0.0002) m bias + white noise sigma ~3 mm/axis (lag-1 autocorr -0.05).
  Bias identical in all 20 target episodes (per-episode means within +-0.001), independent of carton yaw, no drift,
  persists while the carton is held (held jitter 3 mm vs 0.2 mm in train).
  milk_to_eef_pos (obs 0-2) is computed from the perturbed milk_pos => biased by R(q)^T b in the gripper frame.
- Physics unchanged: carton quaternion jitter bit-identical to training; joint response, gripper response, lifted-carton
  geometry agree between envs (run 15). Arm start identical.
- Policy relies mainly on the gripper-frame relative field (W0 col norms 5.3/4.9/3.3 vs 2.9/2.6/3.2 for milk_pos);
  bias on rel field alone changes actions by mean|dA| 0.087 (arm), abs field alone 0.0125, noise alone 0.017.
- Mechanism: the hand descends ~2 cm off the true carton; in 8/10 target failures the carton is pushed 6-22 cm and tilts
  (z 0.84-0.86) before any grasp (training: <2 cm). Grasp onsets delayed to step 150-370 or never.

## Fix A (saved, run 16) — input-pathway edit, first layer
- b0 -= W0[:,7:10]/std * b  (exact cancellation of the milk_pos bias)
- rel field: subtract ghat(q) = f0 + J (q - q0), first-order Taylor of R(q)^T b at q0 = mean eef_quat over task steps:
  b0 -= W0[:,0:3]/std_rel @ (f0 + J (mean_q - q0)); W0[:,52:56] -= W0[:,0:3]/std_rel @ J @ diag(std_q)
  (params saved in /work/fixA_params.npz). Residual gripper-frame error rms 2.3 mm (below the 3 mm noise).
- Offline check: edited policy on raw target obs vs original policy on exactly de-biased target obs:
  mean|dA| 0.0054 (orig 0.0696) => 92% of the action error removed; carry/place >98%; gripper-sign disagreement 0.18% (orig 1.93%).
- Fix B (constant gripper-frame correction, no quaternion term): mean|dA| 0.0226 (67% removed) -> worse, not used.
- Expected: target success near the training rate (~80%+, minus a little for the 3 mm noise, which flips the gripper
  command in only 0.3% of steps). Training-env success will DROP (edited policy there acts as if carton were at -b),
  unavoidable: nothing in a single observation distinguishes the two envs.
- Copy of edit in /work/best_1.
"""
open('/work/notes.md','w').write(notes); print('notes written')
```