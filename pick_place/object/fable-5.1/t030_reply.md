HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy closes the gripper on its plunge trigger regardless of the hand's gripper-frame height above the carton, so on the shorter carton the fingers close at its top edge; a veto on closing while rel z > 4.0 cm makes contact land at ~2.5-3.7 cm in both environments.

The 'place' label was empty (place and back_off coincide), which crashed the per-phase table; I guard against empty phases and rerun the same two analyses: per-phase replacement cost of the candidate h0 units, and the fix-B (global grip bias) comparison of close delay versus gripper opening during recorded holds.

```python
def mx(a): return a.max() if len(a) else float('nan')
print('h0 unit: max|delta joint action| in relevant phases, mean, per-phase max (pre, plunge, grasp, lift, carry)')
for u in cands:
    m = h0[:,u].mean(); pre1_mod = pre1_all + np.outer(m - h0[:,u], W1[:,u])
    out_mod = np.clip(np.tanh(pre1_mod) @ W['W2'].T + W['b2'], -1, 1); d = np.abs(out_mod - a_base)[:,:7].max(1)
    per = [mx(d[labs==l]) for l in ['pre','plunge','grasp','lift','carry']]
    print(f'  {u:3d}: max {d[relevant].max():.3f} mean {d[relevant].mean():.4f} frac>0.05 {(d[relevant]>0.05).mean():.3f} | ' + ' '.join(f'{v:.3f}' for v in per))
print('\nfix B (b2[7] bias): hold steps frac a7<0 | target plunge: first close step relative to tc (per episode)')
for bias in [0.0, -0.5, -1.0, -1.5, -2.0]:
    WB = {k: load_original(k).copy() for k in NAMES}; WB['b2'][7] += bias
    aH = policy_act(WB, Hold_obs)
    delays = []
    for e, tc in sorted(tc_tg.items()):
        aa = policy_act(WB, TG['obs'][e][tc:tc+40]); k = np.where(aa[:,7]>0)[0]; delays.append(int(k[0]) if len(k) else 99)
    print(f'  bias {bias:+.1f}: hold frac open {(aH[:,7]<0).mean():.3f} | delays {delays}')
```