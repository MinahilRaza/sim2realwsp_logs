HYPOTHESIS: The policy relies on finger force to finish opening while its fingertip is already touching the handle; the target gripper is too weak for that, so finger 0 stalls under the arm's forward push while the policy, reading finger 1 as open, keeps pushing, and later it under-commands the pull because the hold reading looks like an empty gripper.

The re-read share is not a knife-edge: the hold pull rises smoothly with it (target 87.7, 97.2, 105.6, 111.8, 117.9 for shares 0, 0.1, 0.2, 0.29, 0.4), and 0.29 is the value at which the hold readings of the two environments coincide (11.9 and 12.0 mm), giving a target pull slightly above training's. In episodes without any lag event the edit changes nothing in approach and entry, and in turn, pull and hold it commands 6-25% more pull, about 8% less turn, and a firmer grip, in both environments. Now I test generalisation of the jam response beyond the eight recorded lag episodes, since the unseen episodes will have other door placements. I take entry-phase states from all 100 training episodes, set the finger readings to a grid of stall patterns (finger 0 from nearly closed to fully open, finger 1 fully or mostly open), and read the gates and commands of the saved policy. The relief should be on whenever finger 0 is part open and behind by more than about 4 mm, off when it is fully open or pinned shut, and the resulting depth command should be non-negative in every episode with the other two axes close to the re-read-only policy.

```python
t_tr = np.arange(500)[None, :].repeat(100, 0)
dist_tr = np.linalg.norm(Otr[:, :, 10:13], axis=2)
ent_mask = (t_tr >= 40) & (t_tr < 60) & (Otr[:, :, 13] < 0.1) & (Otr[:, :, 13] > -0.05) & (Otr[:, :, 6] < 0.01) & (HLt[:, :, 0] > 0.028) & (HLt[:, :, 0] < 0.045) & (Otr[:, :, 60] > 0.015)
ep_idx = np.where(ent_mask)[0]
Sent = Otr[ent_mask]
print('entry reference states: n=%d from %d training episodes' % (len(Sent), len(np.unique(ep_idx))))
print(' f0     f1    | gates A B C (mean) | saved policy cmd [x y z] a7 (mean) | frac of EPISODES with mean depth cmd >= -5 | reread-only cmd [x y z]')
for f1_ in [-0.039, -0.032]:
    for f0_ in [0.002, 0.008, 0.012, 0.016, 0.020, 0.025, 0.030, 0.033, 0.035, 0.037, 0.040]:
        if f0_ > -f1_ + 0.002: continue
        S = with_fingers(Sent, f0_, f1_)
        a = a_out(Wsaved, S); d = local_disp(a); ar = local_disp(a_out(WRE_, S))
        gA, gB, gC = gates_Q(Wsaved, S, infoQ2)
        ep_mean = np.array([d[ep_idx == e, 0].mean() for e in np.unique(ep_idx)])
        print(' %.3f %.3f | %.2f %.2f %.2f | %s %+.2f | %.2f (min over episodes %+.0f) | %s' % (f0_, f1_, gA.mean(), gB.mean(), gC.mean(), d.mean(0).round(0), a[:, 7].mean(), (ep_mean >= -5).mean(), ep_mean.min(), ar.mean(0).round(0)))
# relief direction across episodes: difference saved - reread-only for the pattern (0.025,-0.039), per episode
S = with_fingers(Sent, 0.025, -0.039)
dd = local_disp(a_out(Wsaved, S)) - local_disp(a_out(WRE_, S))
per_ep = np.array([dd[ep_idx == e].mean(0) for e in np.unique(ep_idx)])
print('\nrelief effect (saved minus reread-only) per training episode for pattern (0.025,-0.039): depth q05 %.0f q50 %.0f q95 %.0f | sideways q05 %.0f q50 %.0f q95 %.0f | along-handle q05 %.0f q50 %.0f q95 %.0f' % (*np.quantile(per_ep[:, 0], [.05, .5, .95]), *np.quantile(per_ep[:, 1], [.05, .5, .95]), *np.quantile(per_ep[:, 2], [.05, .5, .95])))
```