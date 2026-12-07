HYPOTHESIS: the target's pot-position sensor adds a constant +9.8 mm world-x bias plus σ ≈ 2.85 mm white noise to the five pot-derived position fields. The bias causes the systematic grasp mislocation (robot0 failures), and Fix A, a b0 calibration, removes it exactly.

On synthetic target observations (all 100 training trajectories with bias and seeded noise), Fix A reduces the systematic action deviation by about 100× in every phase (|mean dev| 0.03–0.04 → 0.0002–0.0005) and halves the RMS deviation (0.056–0.095 → 0.024–0.047). What remains is zero-mean noise response. A per-step feedforward net cannot filter white noise: the common-mode shift is indistinguishable from real pot motion. So the question is whether the noise hits any sensitive decisions. I will look at the tails of the noise-induced deviation for Fix A, especially the gripper commands a7 and a15 during reach/grasp and lift (fraction of steps with |Δa| > 0.2 and > 0.5, and sign flips of the gripper command), and find whether a few hidden units amplify the noise. Rare and small gripper flips would mean the noise is benign and Fix A is sufficient.

```python
A_A = policy_act(WA, O_syn); D = A_A - A_tr_rec
for nm,m in phase_masks.items():
    for a in [7,15]:
        d = D[m][:,a]
        flip = np.mean((np.sign(A_A[m][:,a])!=np.sign(A_tr_rec[m][:,a])) & (np.abs(A_tr_rec[m][:,a])>0.2))
        print(f'{nm:25s} a{a}: frac|d|>0.2 {np.mean(np.abs(d)>0.2):.4f} >0.5 {np.mean(np.abs(d)>0.5):.4f}  sign flips(where |a|>0.2) {flip:.4f}')
    da = np.abs(D[m][:, list(range(7))+list(range(8,15))])
    print(f'{nm:25s} arm dims frac|d|>0.2 {np.mean(da>0.2):.4f} >0.5 {np.mean(da>0.5):.4f} 99.9pct {np.percentile(da,99.9):.3f}')
```