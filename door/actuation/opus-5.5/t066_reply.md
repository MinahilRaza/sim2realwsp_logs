HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. While the force-limited handle turns slowly, the free hand orientation and elbow posture run ahead of it, and the policy, reading turning progress from that posture, switches to its pull phase before the latch.

The joint-space version of the reading edit is less clean than the orientation-only one.

- **Weaker door-state model.** The joint-lead coordinate depends on door placement: residual sd 1.46 in reach and 1.22 in turn, against 0.25 and 0.87 for orientation.
- **Larger side effects.** Training actions shift by up to 0.10 when it is applied fully.
- **Combined edits.** The combination (orientation full, joint half) gives onset a1 0.97 and stall a1 0.68, with training changes up to 0.08. Orientation-only (R1.0) gives 0.92 and 0.55 with changes at most 0.05.

The decisive quantity is not a1 at one onset but how much posture lead the policy tolerates before it stops pushing. Failures reach about 0.4–0.5 rad (handle-equivalent) of lead at the latch, and successes about 0.2–0.3.

Next I measure this tolerance directly. I add increasing amounts of the empirical lead (the mean onset-minus-restored offset in joint and orientation inputs, scaled per radian of lead) to training turn states at handle 0.9–1.13. Then I record a1 for the original and each reading-edit candidate. A candidate that keeps a1 near 1 out to about 0.8 rad of lead has a robust margin over the observed failures; one that tolerates only about 0.5 would be fragile.

```python
dlead = (OnS - OnR).mean(0); dlead[[i for i in range(64) if i not in list(range(14,35))+qi]] = 0.0
L_on = np.mean([lead(OnS[i,14:21]-OnR[i,14:21]) for i in range(len(OnS))]); print('mean onset lead (rad handle-equiv)', L_on.round(2))
dl1 = dlead / L_on      # obs offset per rad of lead
S_l = Oall[(Oall[:,13]>0.9)&(Oall[:,13]<1.13)&(Oall[:,6]<0.05)]
S_l_tg = np.concatenate([O_tg[e][(O_tg[e,:,13]>0.9)&(O_tg[e,:,13]<1.13)&(np.arange(500)<ons.get(e,500))] for e in range(20) if e!=9])
leads = [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
print('a1 (mean) vs added lead (rad):', leads)
for name, Wd in [('orig', Wo), ('R1.0', RS['R1.0']), ('RQ1+RJ.5', RS['RQ1+RJ.5']), ('RQ1+RJ1', RS['RQ1+RJ1'])]:
    row = [policy_act(Wd, S_l + L*dl1[None])[:,1].mean() for L in leads]
    row2 = [policy_act(Wd, S_l_tg + L*dl1[None])[:,1].mean() for L in leads]
    print(f'{name:10s} train hq.9-1.13: {np.round(row,2)} | target pre-onset hq.9-1.13: {np.round(row2,2)}')
```