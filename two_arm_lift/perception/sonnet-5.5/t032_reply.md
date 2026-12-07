HYPOTHESIS: the target's pot-position sensor adds a constant +9.8 mm world-x bias plus σ ≈ 2.85 mm white noise to the five pot-derived position fields. The policy servos the hands toward the biased handle estimate, mainly through the gripper-to-handle inputs, so both hands drift about +1 cm in x and robot0's fragile grasp fails more often. Fix A (b0 calibration, saved) cancels the bias exactly.

The saved edit is verified: only b0 changed (max change 0.20), and the other tensors are identical to the original. For the final robustness report I will tabulate how much Fix A changes the actions (|a_A − a_orig|) on all recorded observations: target and training, by phase and by robot, including the gripper dimensions. The change should be moderate and spread evenly over phases, with no phase where gripper commands flip wholesale, since the edit is a pure 1 cm input recalibration. A large or concentrated change somewhere would be a warning sign.

```python
def change_table(O, ph, label):
    A0 = policy_act(W_orig, O.reshape(-1,119)); A1 = policy_act(WA, O.reshape(-1,119)); d = np.abs(A1-A0)
    phf = ph.reshape(-1,6)
    masks = {'pre_reach': ~(phf[:,0]|phf[:,1]|phf[:,2]|phf[:,3]|phf[:,4]), 'reach/grasp no lift': (phf[:,0]|phf[:,1]|phf[:,2]|phf[:,3])&~phf[:,4], 'lifted': phf[:,4]}
    for nm,m in masks.items():
        flips = np.mean([(np.sign(A1[m][:,a])!=np.sign(A0[m][:,a]))&(np.abs(A0[m][:,a])>0.2) for a in [7,15]])
        print(f'{label:7s} {nm:20s} n={m.sum():5d} mean|da| arm0 {d[m][:,0:7].mean():.3f} arm1 {d[m][:,8:15].mean():.3f} grip0 {d[m][:,7].mean():.3f} grip1 {d[m][:,15].mean():.3f} max {d[m].max():.2f} grip flips {flips:.4f}')
change_table(O_tg, tg['phases'], 'target'); change_table(O_tr, tr['phases'], 'train')
```