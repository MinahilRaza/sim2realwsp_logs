HYPOTHESIS: The policy relies on finger force to finish opening while its fingertip is already touching the handle; the target gripper is too weak for that, so finger 0 stalls under the arm's forward push while the policy, reading finger 1 as open, keeps pushing, and later it under-commands the pull because the hold reading looks like an empty gripper.

The built candidate reproduces the emulation. In the persistent jams the depth command goes from about -33 to +8 to +32 mm/step with the sideways command unchanged and the along-handle command non-negative. In the brief jams it gives a depth-only back-off of +17 to +30. In the pinned-finger sets the compensation restores the original behaviour (target ep9: original -1, -28, 0; re-read alone +14, -30, -10; candidate +2, -28, -1). The offline checks this candidate must pass before saving are these: the relay must be active only in entry-phase lag states and never in approach, pull or hold; the pinned-finger detector must not fire outside pinned states; with all gates off the actions must stay close to the re-read-only policy despite three repurposed units; and the hold-phase pull command must keep the full re-read gain (target about 112, training about 108). I will tabulate gate activity and action changes by phase for both data sets and list every episode in which each gate fires.

```python
for nm, O, succ_ in [('TRAIN', Otr, succ_tr), ('TARGET', Otg, succ_tg)]:
    S = O.reshape(-1, 64)
    Ao = np.clip(policy_forward(WORIG_, S)[5], -1, 1).reshape(O.shape[0], 500, 8)
    Ar = np.clip(policy_forward(WRE_, S)[5], -1, 1).reshape(O.shape[0], 500, 8)
    Aq = np.clip(policy_forward(WQ, S)[5], -1, 1).reshape(O.shape[0], 500, 8)
    gA, gB, gC = [g.reshape(O.shape[0], 500) for g in gates_Q(WQ, S, infoQ)]
    pm = phase_masks(O)
    print(nm)
    print('  phase            n      | mean|dA| Q vs orig, Q vs reread | frac gate>0.5: A  B  C | pull_rate x1e3 orig, reread, Q | a7 orig, Q')
    for pn, m in pm.items():
        if m.sum() == 0: continue
        print('  %-15s %6d | %.3f %.3f | %.4f %.4f %.4f | %6.1f %6.1f %6.1f | %+.2f %+.2f' % (pn, m.sum(), np.linalg.norm(Aq[m] - Ao[m], axis=1).mean(), np.linalg.norm(Aq[m] - Ar[m], axis=1).mean(), (gA[m] > 0.5).mean(), (gB[m] > 0.5).mean(), (gC[m] > 0.5).mean(),
              1000 * pull_rate(Ao[m]).mean(), 1000 * pull_rate(Ar[m]).mean(), 1000 * pull_rate(Aq[m]).mean(), Ao[m][:, 7].mean(), Aq[m][:, 7].mean()))
    off = (gA < 0.02) & (gB < 0.02) & (gC < 0.02)
    dv = np.linalg.norm(Aq - Ar, axis=2)
    print('  all gates < 0.02: n=%d ; Q vs reread-only: mean %.4f q99 %.4f max %.4f' % (off.sum(), dv[off].mean(), np.quantile(dv[off], .99), dv[off].max()))
    print('  episodes with C>0.5:', [(int(e), int((gC[e] > 0.5).sum()), 'S' if succ_[e] else 'F') for e in np.where((gC > 0.5).any(1))[0]])
    print('  episodes with B>0.5:', [(int(e), int((gB[e] > 0.5).sum()), 'S' if succ_[e] else 'F') for e in np.where((gB > 0.5).any(1))[0]])
    mB = (gB > 0.5) & (gA < 0.5)
    print('  states with B on but A off: %d ; max B outside entry phase (hq>0.3 or hinge>0.02): %.3f ; max C outside entry phase: %.3f ; max A there: %.3f' % (mB.sum(), gB[(O[:, :, 13] > 0.3) | (O[:, :, 6] > 0.02)].max(), gC[(O[:, :, 13] > 0.3) | (O[:, :, 6] > 0.02)].max(), gA[(O[:, :, 13] > 0.3) | (O[:, :, 6] > 0.02)].max()))
    if mB.sum():
        e_, t_ = np.where(mB)
        print('     B-on/A-off examples (ep,t,f0,f1,hq):', [(int(e_[i]), int(t_[i]), round(float(O[e_[i], t_[i], 60]), 4), round(float(O[e_[i], t_[i], 61]), 4), round(float(O[e_[i], t_[i], 13]), 2)) for i in range(min(8, len(e_)))])
```