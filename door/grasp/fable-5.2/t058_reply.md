HYPOTHESIS: The policy times its lateral approach and advance for the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 gets pinned beside the handle or butts on its face while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The 4 cm candidate passes all three stated checks. With the detector off it deviates from the re-read-only policy by 0.011-0.013 on average (max 0.12). In pull and hold its pull command is identical to the saved edit (target hold 87.7 to 111.9, training 98.6 to 108.2, so the two environments now match). In lag states the share commanding zero or retreat rises from 0.20 to 0.98 in the target (saved edit 0.94) and from 0.66 to 0.92 in training, with the gripper commanded open (-0.95). Before saving, I want to re-examine the third target failure, ep1, where the door reached 0.303 rad and sagged to 0.271, because the pull part of the fix rests on it. I will trace the hinge angle, finger readings and pull command (original versus edited) through ep1 and compare final hinge angles and hold-phase pull commands across all target and training episodes. If ep1's pull command is low because of its finger reading and the edit lifts it to the level of episodes that hold the door at the 0.4 limit, the re-read is doing what it should.

```python
An_tg = acts(Wnew, Otg); Ao_tg = acts(WORIG_, Otg)
An_tr = acts(Wnew, Otr); Ao_tr = acts(WORIG_, Otr)
print('TARGET per-episode: final hinge | max hinge | hold-phase mean f0, f1 | pull_rate x1e3 orig -> new (states with hinge>0.2)')
for e in range(20):
    hg_ = Otg[e, :, 6]; m = hg_ > 0.2
    if m.sum():
        print(' ep%2d %s final %.3f max %.3f | n=%3d f0 %.4f f1 %.4f | pull %6.1f -> %6.1f | a7 %+.2f -> %+.2f' % (e, 'S' if succ_tg[e] else 'F', hg_[-1], hg_.max(), m.sum(), Otg[e, m, 60].mean(), Otg[e, m, 61].mean(), 1000 * pull_rate(Ao_tg[e, m]).mean(), 1000 * pull_rate(An_tg[e, m]).mean(), Ao_tg[e, m, 7].mean(), An_tg[e, m, 7].mean()))
    else:
        print(' ep%2d %s final %.3f max %.3f | never >0.2' % (e, 'S' if succ_tg[e] else 'F', hg_[-1], hg_.max()))
print('\nTARGET ep1 trace')
print('  t   hinge  hq    f0     f1     pull orig -> new   a7 orig new')
for t in list(range(200, 300, 10)) + list(range(300, 500, 25)) + [499]:
    o = Otg[1, t]
    print(' %3d %.3f %.3f %.4f %.4f  %6.1f -> %6.1f   %+.2f %+.2f' % (t, o[6], o[13], o[60], o[61], 1000 * pull_rate(Ao_tg[1, t]), 1000 * pull_rate(An_tg[1, t]), Ao_tg[1, t, 7], An_tg[1, t, 7]))
# training: distribution of final hinge and hold-phase finger readings
fin = Otr[:, -1, 6]
print('\nTRAIN final hinge: n>0.39: %d, 0.3-0.39: %d, <0.3: %d' % ((fin > 0.39).sum(), ((fin > 0.3) & (fin <= 0.39)).sum(), (fin <= 0.3).sum()))
m = Otr[:, :, 6] > 0.3
print('TRAIN hold: f0 q05 %.4f q50 %.4f q95 %.4f | f1 q05 %.4f q50 %.4f q95 %.4f' % (*np.quantile(Otr[:, :, 60][m], [.05, .5, .95]), *np.quantile(Otr[:, :, 61][m], [.05, .5, .95])))
m = Otg[:, :, 6] > 0.3
print('TARGET hold: f0 q05 %.4f q50 %.4f q95 %.4f | f1 q05 %.4f q50 %.4f q95 %.4f' % (*np.quantile(Otg[:, :, 60][m], [.05, .5, .95]), *np.quantile(Otg[:, :, 61][m], [.05, .5, .95])))
fin_t = Otg[:, -1, 6]
print('TARGET final hinge sorted:', np.sort(fin_t).round(3))
```