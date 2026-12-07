HYPOTHESIS: The policy times its lateral approach and advance for the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 gets pinned beside the handle or butts on its face while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The 4 cm edit is saved and matches the built tensors exactly; a copy is in /work/best_2 and the notes are updated. One risk remains that I can examine with data. After a jam releases, training episodes 9 and 56 ended "blocked short": fingers fully open, pushing forward about 4 cm from the handle with no progress, and three other training failures (34, 49, 78) end the same way. My retreat response moves the gripper sideways and along the handle as well as back, so I need to know what gripper-frame offsets allow a successful entry and whether a returning gripper is likely to land inside that window. I will collect the sideways and along-handle offsets at the moment the handle enters the gripper in all successful episodes of both environments, and compare them with the offsets in the blocked-short states and in the jam states. If successful entries occupy a clear window and the blocked states lie outside it on one side, I can judge whether the retreat's drift direction helps or hurts.

```python
def entry_stats(O, HL, succ_):
    rows = []
    for e in range(O.shape[0]):
        hx = HL[e, :, 0]; hq_ = O[e, :, 13]
        idx = np.where((hx < 0.025) & (np.arange(500) > 30) & (O[e, :, 60] > 0.03))[0]
        if len(idx):
            t = idx[0]
            rows.append((e, bool(succ_[e]), t, HL[e, t, 0], HL[e, t, 1], HL[e, t, 2], O[e, t, 60], O[e, t, 61], hq_[t]))
    return rows
for nm, O, HL, succ_ in [('TRAIN', Otr, HLt, succ_tr), ('TARGET', Otg, HLg, succ_tg)]:
    rows = entry_stats(O, HL, succ_)
    r = np.array([(x[3], x[4], x[5], x[2]) for x in rows if x[1]])
    print(nm, 'successful episodes with entry (hl_x<25mm, f0>0.03): n=%d' % len(r))
    for j, lab in enumerate(['hl_x', 'hl_y', 'hl_z']):
        print('   %s at entry (mm): min %.1f q05 %.1f q50 %.1f q95 %.1f max %.1f' % (lab, *(1000 * np.quantile(r[:, j], [0, .05, .5, .95, 1]))))
    print('   entry step: q05 %d q50 %d q95 %d' % tuple(np.quantile(r[:, 3], [.05, .5, .95])))
    fails = [x for x in rows if not x[1]]
    print('   failed episodes that still had an entry event:', [(x[0], x[2], np.round(1000 * np.array(x[3:6]), 1).tolist()) for x in fails])
    noentry = [e for e in range(O.shape[0]) if e not in [x[0] for x in rows]]
    print('   episodes with no entry event:', noentry)
    for e in noentry:
        t = 499
        print('      ep%d %s final hl(mm) %s f0 %.3f f1 %.3f hq %.2f | hl at t=150 %s' % (e, 'S' if succ_[e] else 'F', np.round(1000 * HL[e, t], 1), O[e, t, 60], O[e, t, 61], O[e, t, 13], np.round(1000 * HL[e, 150], 1)))
# offsets 6 steps before entry (during the final advance, hl_x ~ 30-40mm) in successes: the window the gripper must be in when fingertips reach the handle
for nm, O, HL, succ_ in [('TRAIN', Otr, HLt, succ_tr), ('TARGET', Otg, HLg, succ_tg)]:
    ys = []; zs = []
    for e in range(O.shape[0]):
        if not succ_[e]: continue
        idx = np.where((HL[e, :, 0] < 0.033) & (np.arange(500) > 30) & (O[e, :, 60] > 0.03))[0]
        if len(idx):
            ys.append(HL[e, idx[0], 1]); zs.append(HL[e, idx[0], 2])
    print(nm, 'at fingertip-contact depth (hl_x<33mm, f0>0.03) in successes: hl_y mm q05 %.1f q50 %.1f q95 %.1f max %.1f | hl_z mm min %.1f q05 %.1f q50 %.1f q95 %.1f' % (*(1000 * np.quantile(ys, [.05, .5, .95, 1])), *(1000 * np.quantile(zs, [0, .05, .5, .95]))))
```