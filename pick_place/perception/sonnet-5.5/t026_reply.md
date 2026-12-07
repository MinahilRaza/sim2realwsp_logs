HYPOTHESIS: The only target difference is the corrupted carton-position observation (constant world bias b ≈ (+1.49, +1.50, 0) cm plus about 3 mm white noise, in milk_pos and, rotated by the gripper orientation, in milk_to_eef_pos). The bias drives the failures, and edit B fixes it where it enters.

The bias is constant throughout the episode, not only during the first 40 steps where I measured it. Near the 5 cm threshold after step 120, the ground-truth reach flag agrees with the de-biased carton distance at 95.0% of steps versus 84.9% for the raw one (97.1% vs 88.8% after step 200). So the input-level correction is valid in every phase, including lift, carry, place and back-off. I'm now updating /work/notes.md with the full evidence, the alternatives and their numbers. I'll also verify the submitted tensors: only W0 (the 4 eef_quat columns) and b0 should differ from the original, the edit should match B exactly, and the /work/best_1 copy should be identical. Finally, I'll check that zero-mean sensor noise does not produce a systematic mean action shift through the tanh nonlinearities with B. A non-negligible shift would be a reason to consider a noise-specific edit.

```python
Wc = current_weights()
for k in NAMES:
    diff = np.abs(Wc[k]-W_orig[k])
    if diff.max()>0:
        cols = np.where(diff.reshape(diff.shape[0],-1).max(0)>0)[0] if diff.ndim==2 else 'vector'
        print(k, 'changed; max |d|', diff.max().round(4), 'changed columns', cols)
    else: print(k, 'unchanged')
print('W0 eef_quat columns', list(range(64))[s_q])
print('best_1 identical:', all(np.array_equal(np.load(f'/work/best_1/{k}.npy'), Wc[k]) for k in ['W0','b0']))
# systematic mean shift from zero-mean noise (B on bias+noise vs clean original)
Abn = act(WB, Opn)
ms = (Abn-A0)
print('mean signed action shift from noise, pre-grasp', ms[pre][:,:8].mean(0).round(4), ' near', ms[near][:,:8].mean(0).round(4))
notes += """
## Edits (runs 16-25)
- Exact sensor model applied to 100 train rollouts (bias only): orig pre-grasp |da| 0.095, near-grasp 0.129; m2e path 0.087, milk_pos path 0.012; noise-only 0.016.
- A (constant): b0 -= W0[:,mp] b/sd_mp + W0[:,m2e] R(q0)^T b/sd_m2e, q0 = mean grasp-onset eef_quat. Residual pre 0.023 near 0.028; on target states 0.021-0.032.
- B (orientation-aware, SUBMITTED, saved run 20, copy /work/best_1): same milk_pos term + 1st-order Taylor of R(q)^T b (quadratic form in quat) at q0,
  folded into W0 eef_quat columns (-W0[:,m2e] diag(1/sd_m2e) J diag(sd_q)) and b0. Linearization err median 0.4 mm near grasp, 99% 8 mm all states.
  Residual (bias): pre 0.004 near 0.002 post 0.005; bias+noise = noise floor (0.017 vs 0.016). Target states vs exact-debiased ref: 0.003.
  Cartesian: orig pushes eef +0.9 mm/step along b (cos 0.90); B 0.014 mm/step; A 0.12 mm/step.
  Robust: +-20% |b| -> 0.016-0.023; +-20 deg rot -> 0.029; z+3mm -> 0.006; q0 choice irrelevant (0.002).
- C (correct only top-k first-layer units): effect distributed; top-10 units 15% of |dh0|; top-40 residual 0.033 -> rejected.
- Train env (clean obs): A/B shift actions like a -b bias (0.08-0.095) -> reported train score likely drops (~ to orig-in-target level).
- Noise: gripper sign flips 0.3% held, 1% pre-grasp; not worth an edit.
- b constant late in episodes: reach flag near threshold after t>120 agrees 95.0% debiased vs 84.9% raw (run 25).
- Selected target seeds suggest orig target success ~22/32 (if first-10-by-seed selection) vs 85% train.
"""
open('/work/notes.md','w').write(notes)
print('notes updated')
```