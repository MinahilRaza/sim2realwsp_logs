HYPOTHESIS: The 1.2x larger target pot puts the handle bar 2.8 cm higher and 1.4 cm farther out. The policy follows a learned reach path anchored to its joint configuration, with an early feedforward descent calibrated for the training bar height. In the target this brings the fingers to bar height while still inward, so they land on the bar or rim.

Run 75 found a much cleaner configuration perception shift. Using only the shoulder and elbow joints (0-3), the commanded hand-rotation change drops to 0.012-0.022 (base about 0.1), against 0.04-0.12 with the full shift. On its own it still doesn't change the early approach, as expected.

The logical combination is the clean configuration shift plus a size-gated upward drive. The drive physically keeps the arm about 2.8 cm above its trained path. The shift makes the policy perceive the arm as on its trained path. That should remove the "higher → hold back radially" coupling that made the drive alone slow the outward motion.

Next I'll test this combination in the approach model at drive strengths of 0.5, 0.75 and 1.0x the hold-calibrated values, with both perception variants. A good result would be crossing at a training-like step (about 22-25) and radial offset (about -2 to -3 cm), with little hovering.

```python
def run_paths3(D, eps, amps_z=(0,0), perc=None, T=61):
    pa = policy_act
    nz = {r: np.abs(Jz[r]).max() for r in (0,1)}
    def pa2(W_, obs_):
        o = perceive_dq(obs_, perc) if perc else obs_
        a = pa(W_, o).copy()
        a[...,0:7]  = np.clip(a[...,0:7]  + amps_z[0]*Jz[0]/nz[0], -1, 1)
        a[...,8:15] = np.clip(a[...,8:15] + amps_z[1]*Jz[1]/nz[1], -1, 1)
        return a
    globals()['policy_act'] = pa2
    try:
        P = {0:[],1:[]}
        for ep in eps:
            trj,_ = model_rollout(Wc, D, ep, T=T); d0,d1 = handle_frame_path(trj); P[0].append(d0); P[1].append(d1)
    finally: globals()['policy_act'] = pa
    return {r: np.array(P[r]) for r in (0,1)}
for perc in ['up','up+out']:
    for fz in [0.5, 0.75, 1.0]:
        P = run_paths3(tg, range(20), (0.42*fz, 0.60*fz), perc)
        print(f'TARGET {perc:6s} + drive {fz:.2f}:', cross_stats(P))
```