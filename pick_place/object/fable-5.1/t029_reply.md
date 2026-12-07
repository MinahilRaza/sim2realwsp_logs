HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy closes the gripper on its plunge trigger regardless of the hand's gripper-frame height above the carton, so on the shorter carton the fingers close at its top edge (rel z ≥ 0.05 at contact fails, ≤ 0.036 succeeds); a veto on closing while rel z > 4.0 cm makes contact land at ~2.5-3.7 cm in both environments.

No existing h0 unit is dominated by rel z (max 10% share), so the comparator must replace one h0 unit; the cost of that replacement (not the veto itself) is what perturbs the joint actions. I will now (1) rank the h0 candidates by their replacement cost restricted to the task-relevant phases (approach, plunge, hold, place), excluding idle post-success steps, and (2) quantify the alternative fix B (global grip bias) on the same data: how far it delays the close on target plunges versus how often it would open the gripper during recorded holds — I expect B to fail the hold check, which would justify choosing the comparator.

```python
# phase labels for Oall samples
labs = []
for e in range(0,100,5):
    tc = tc_of.get(e, None)
    for t in range(500):
        l = phase_label(TR, e, t)
        if l=='pre' and tc is not None and t >= tc: l = 'plunge'
        labs.append(l)
for e in range(20):
    tc = tc_tg.get(e, None)
    for t in range(500):
        l = phase_label(TG, e, t)
        if l=='pre' and tc is not None and t >= tc: l = 'plunge'
        labs.append(l)
labs = np.array(labs); relevant = labs != 'done'
print('phase counts:', {l: int((labs==l).sum()) for l in np.unique(labs)})
cands = [170, 31, 86, 121, 241, 152, 153, 184, 113, 75]
print('h0 unit: max|delta joint action| in relevant phases, mean, per-phase max (pre, plunge, grasp, lift, carry, place)')
for u in cands:
    m = h0[:,u].mean(); pre1_mod = pre1_all + np.outer(m - h0[:,u], W1[:,u])
    out_mod = np.clip(np.tanh(pre1_mod) @ W['W2'].T + W['b2'], -1, 1); d = np.abs(out_mod - a_base)[:,:7].max(1)
    per = [d[labs==l].max() for l in ['pre','plunge','grasp','lift','carry','place']]
    print(f'  {u:3d}: max {d[relevant].max():.3f} mean {d[relevant].mean():.4f} | ' + ' '.join(f'{v:.3f}' for v in per))
# fix B: global grip bias
print('\nfix B (b2[7] bias): hold steps frac a7<0 | target plunge: first close step relative to tc (per episode)')
for bias in [0.0, -0.5, -1.0, -1.5, -2.0]:
    WB = {k: load_original(k).copy() for k in NAMES}; WB['b2'][7] += bias
    aH = policy_act(WB, Hold_obs)
    delays = []
    for e, tc in sorted(tc_tg.items()):
        aa = policy_act(WB, TG['obs'][e][tc:tc+40]); k = np.where(aa[:,7]>0)[0]; delays.append(int(k[0]) if len(k) else 99)
    print(f'  bias {bias:+.1f}: hold frac open {(aH[:,7]<0).mean():.3f} | delays {delays}')
```