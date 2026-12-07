HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. While the force-limited handle turns slowly, the free hand orientation runs ahead of it, and the policy, reading turning progress from hand orientation (direction Dq), switches to its pull phase before the latch.

The plant-variation test shows acceleration halving buys almost no robustness: under kp 35 or a 3-step delay, 25–33% of turn states become unstable either way. Halving both velocity and acceleration inputs keeps the loop stable across all tested variations (at most 8% of turn states unstable, reach fully stable), so it is the only latency add-on with real robustness value. But it shifted training phase-mean actions by 0.27–0.39.

Before deciding, I need to know where that shift lands. Halving the velocity reading removes part of the policy's own damping and makes the steady motion faster. If that speed-up falls on the free joints 0 and 5 during the turn, it would grow the posture lead that causes the failures, which would argue against including it. If it is mostly in reach, or on the force-limited joints, it is harmless or helpful.

This run prints the per-joint phase-mean action shift of the velocity-and-acceleration halving relative to R1.0, in both environments. It also gives the joint speeds the shift implies relative to the handle (via the free-speed model), the push along the lever, and the lead tolerance with the add-on.

```python
Wv = VAR['R1.0+vel.5acc.5']; Wr = VAR['R1.0']
pr_tr = phase_means(Wr, O_tr, trS[:40]); pv_tr = phase_means(Wv, O_tr, trS[:40])
pr_tg = phase_means(Wr, O_tg, [e for e in range(20) if e!=9]); pv_tg = phase_means(Wv, O_tg, [e for e in range(20) if e!=9])
for i, lab in enumerate(['reach','turn','pull']):
    print(f'{lab:5s} train R1.0 {np.round(pr_tr[i],2)}  +vel/acc.5 shift {np.round(pv_tr[i]-pr_tr[i],2)}')
    print(f'{"":5s} targ  R1.0 {np.round(pr_tg[i],2)}  +vel/acc.5 shift {np.round(pv_tg[i]-pr_tg[i],2)}')
# free joints relative speed in target turn (pre-onset states): mean a0, a5 with/without
print('target pre-onset turn mean a (R1.0)      ', np.round(policy_act(Wr, pre_tg).mean(0),2))
print('target pre-onset turn mean a (+vel/acc.5)', np.round(policy_act(Wv, pre_tg).mean(0),2))
push_stats(Wr, pre_tg, 25, 'target R1.0'); push_stats(Wv, pre_tg, 25, 'target R1.0+vel/acc.5')
print('lead tol +vel/acc.5:', np.round([policy_act(Wv, S_l_tg + L*dl1[None])[:,1].mean() for L in leads],2))
```