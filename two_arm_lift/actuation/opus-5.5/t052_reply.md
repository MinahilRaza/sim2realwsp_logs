HYPOTHESIS: Robot0's joint damping in the target environment is about half the training value, so robot0 moves too fast and overshoots, disturbing the pot during reach, grasp and hold.

The decomposition is clear. A's floor is almost entirely the clipping limit, not the frozen units: A scores 0.491 against 0.482 for the best in-network law V1 at kd=7.07. The ideal outside-the-network law would reach 0.087. Freezing the 14 units costs only 0.12 on the training plant. So whatever A cannot fix happens on steps where robot0's pre-clip commands are far beyond ±1. There the clip removes the added damping, and in the target plant saturated joints accelerate to about 0.26 rad/s instead of 0.16.

I now want to know how far beyond the clip those commands go, and in which phases. I will also test, on the model law only, whether a smaller output scale with a matching smaller K trades a little small-signal accuracy for much less clipping. The pairs (s, K) are chosen on the continuous-time steady-speed relation s = 0.5(1 + 0.354K) rather than searched. If saturated commands are mostly just above 1, a lower s would recover much of the V2 benefit. If they are typically 2-3, no linear edit can, and A at K=2 stays the right choice.

```python
for D, nm in [(tg, 'target'), (tr, 'train')]:
    obs = D['obs']; ph = D['phases']
    po = pre_out(Wo, obs)[..., :7]
    first_g = np.where(D['phase_first_step'][:, 2] < 0, 500, D['phase_first_step'][:, 2])
    first_l = np.where(D['phase_first_step'][:, 4] < 0, 500, D['phase_first_step'][:, 4])
    T = np.arange(500)[None, :]
    seg = {'approach (<grasp0)': T < first_g[:, None],
           'grasp..lift': (T >= first_g[:, None]) & (T < first_l[:, None]),
           'after lift': T >= first_l[:, None]}
    for sn, msk in seg.items():
        a = np.abs(po[msk])
        satf = (a > 1).mean(0)
        q = np.quantile(a[a > 1], [0.25, 0.5, 0.75, 0.9]) if (a > 1).any() else [np.nan]*4
        print('%-7s %-19s n=%5d sat/joint %s | |pre| given sat q25/50/75/90 %s' % (nm, sn, msk.sum(), np.round(satf, 2), np.round(q, 2)))
# model-law comparison on target/train free states (law only, no weights): pairs on s = 0.5(1+0.354K)
for lab_, OB in [('target', OBS_free_tg), ('train', OBS_free_tr)]:
    Mref = closed_loop_M(*JC[(lab_, 'orig')], kd=14.14)
    for s_, K_ in [(0.87, 2.0), (0.75, 1.4), (0.65, 0.85), (0.5, 0.0)]:
        Jx = jac_virtual_V1(OB, s_, K_)
        vals = [np.median(mdist_qv(closed_loop_M(*Jx, kd=kd_), Mref, 8)) for kd_ in (5.66, 7.07, 8.5, 14.14)]
        print('%-7s V1 s=%.2f K=%.2f  kd5.66 %.3f kd7.07 %.3f kd8.5 %.3f kd14.14 %.3f' % (lab_, s_, K_, *vals))
```