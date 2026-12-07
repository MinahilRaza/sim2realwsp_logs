HYPOTHESIS: the target gripper is slower (finger speed capped at 0.05 m/s), so the fingers the policy re-opens during the final approach are still half-closed when the eef reaches the lever and a finger jams on it; the policy's gripper schedule (close at start, reopen late in the approach) is tuned to the faster training gripper.

The gripper action acts through its sign (any negative a7 gives the same opening acceleration, ≈+0.006 m/s per step), so magnitude cannot speed the fingers up — only the *timing* of opening can be changed; and door holding does not require closed fingers (successful training episodes end with finger positions anywhere from 0.013 to 0.039, no training episode drifts back). So the candidate fix is to make the policy open the gripper earlier in the approach (or not close it at all), leaving arm actions untouched. To design it I now measure the policy's gripper schedule as a function of eef–handle distance and time in training, and check how much the arm actions depend on the gripper_qpos inputs (counterfactually setting the fingers fully open in approach observations), which tells me whether arriving with open fingers would perturb the arm trajectory.

```python
W = current_weights()
d_all = np.linalg.norm(fld(otr, 'handle_to_eef_pos'), axis=-1)
a7_all = atr[..., 7]
print('a7 by distance bin (training):')
for lo, hi in [(0.2, 0.3), (0.15, 0.2), (0.1, 0.15), (0.08, 0.1), (0.06, 0.08), (0.05, 0.06), (0.04, 0.05), (0.03, 0.04), (0.02, 0.03), (0.0, 0.02)]:
    m = (d_all >= lo) & (d_all < hi)
    print(f'd in [{lo:.2f},{hi:.2f}) n={m.sum():6d} mean a7 {a7_all[m].mean():+.3f} frac a7<0 {(a7_all[m] < 0).mean():.2f}')
print('a7 by time (train mean over eps):', [f'{t}:{a7_all[:, t].mean():+.2f}' for t in [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 80]])
print('gripper_qpos0 by time (train mean):', [f'{t}:{fld(otr, "gripper_qpos")[:, t, 0].mean():.3f}' for t in [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 80]])
# arm sensitivity to gripper_qpos inputs in approach obs (d in 0.03..0.12)
m = (d_all > 0.03) & (d_all < 0.12)
ob = otr[m]
ob_cf = ob.copy(); ob_cf[:, 60] = 0.04; ob_cf[:, 61] = -0.04; ob_cf[:, 62:64] = 0.0
a_orig = policy_act(W, ob); a_cf = policy_act(W, ob_cf)
print('approach obs n=', len(ob), ' mean |da| per action dim when fingers set fully open:', np.abs(a_cf - a_orig).mean(0).round(3))
print('mean da:', (a_cf - a_orig).mean(0).round(3))
```