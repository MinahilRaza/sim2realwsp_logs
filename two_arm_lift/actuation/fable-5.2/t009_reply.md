HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment (stiffness and robot1 unchanged), so robot0 overshoots and oscillates; within the command range the training response is restored exactly by a' = 0.856*a - 1.93*v on robot0's seven joints, and the remaining difference is a higher cruise speed when the policy's command is saturated.

The split scoring is clear. In the 72% of joint-steps where the command is inside the clip range, the law 0.856*raw - 1.93*v brings the mismatch from 0.011-0.016 rad/s down to 0.0001-0.0005, a pure gain of 0.556 makes it worse (0.016-0.019), and scaling the velocity-reading input weights by 1.82 also makes it worse (0.018-0.025) while changing robot1's arm commands by 0.2 rms although robot1's dynamics did not change. The hold-phase fit in training gives implied constants of about (0.86-0.90, 1.5-1.9) on most joints, close to the free-motion pair and below the continuous-time value 2.86, so the step-matched pair is the better supported choice in both regimes. The open issue is the saturated 28% of joint-steps, where every law still lets robot0 gain about 0.013 rad/s more per step than in training. Before deciding whether that needs anything beyond linear damping, I will look for its footprint in the data: if robot0 outruns robot1 when both push at the limit, the pot should tilt toward robot1 during the lift in target episodes more than in training. I will compare the height difference of the two handles and the pot tilt during the lift, the reach geometry (where the grip site starts relative to the handle and which joints do the travelling), and joint 1's command profile over the reach. A clear handle0-high tilt in target lifts would mean saturated overspeed matters; similar tilt statistics would mean the early bump and the oscillation, which linear damping addresses, are the main problem.

```python
# 1) lift asymmetry: handle0 z - handle1 z and tilt between lift onset and success, train vs target
def lift_stats(d, sel):
    out = []
    for i in sel:
        pf = d['phase_first_step'][i]
        l0, s0 = pf[4], pf[5]
        if l0 < 0:
            continue
        end = s0 if s0 > l0 else min(l0 + 80, 499)
        seg = slice(l0, end + 1)
        dz = d['obs'][i, seg, 9] - d['obs'][i, seg, 12]
        tl = pot_tilt(d['obs'][i, seg, 3:7])
        out.append([dz.mean() * 100, dz[np.abs(dz).argmax()] * 100, tl.max(), end - l0])
    return np.array(out)
ls_tr = lift_stats(tr, range(100)); ls_tg = lift_stats(tg, range(20))
ls_tgs = lift_stats(tg, np.where(succ_t)[0]); ls_trm = lift_stats(tr, j_idx)
for nm, a in [('train all', ls_tr), ('train matched 20', ls_trm), ('target all', ls_tg), ('target successes', ls_tgs)]:
    print('%-18s n=%d | mean (handle0 z - handle1 z) during lift: median %.2f cm, 10-90%% [%.2f, %.2f] | extreme dz median %.2f cm | max tilt median %.1f deg (90%%: %.1f) | lift duration median %d' % (
        nm, len(a), np.median(a[:, 0]), *np.percentile(a[:, 0], [10, 90]), np.median(a[:, 1]), np.median(a[:, 2]), np.percentile(a[:, 2], 90), np.median(a[:, 3])))

# whole-episode tilt after lift
print('max tilt over episode: train median %.1f (90%%: %.1f) | target succ median %.1f | target fail median %.1f' % (
    np.median(tilt_r.max(1)), np.percentile(tilt_r.max(1), 90), np.median(tilt_t[succ_t].max(1)), np.median(tilt_t[~succ_t].max(1))))

# 2) reach geometry
e0 = tr['obs'][:, 0, 54:57]; hd0 = tr['obs'][:, 0, 7:10]
print('robot0 grip site at t=0 (mean):', e0.mean(0), ' handle0 at t=0 (mean):', hd0.mean(0), ' gripper0_to_handle0 mean:', tr['obs'][:, 0, 13:16].mean(0), ' std', tr['obs'][:, 0, 13:16].std(0))
print('robot0 joint travel over steps 0-25, train mean (rad):', (tr['obs'][:, 25, 19:26] - tr['obs'][:, 0, 19:26]).mean(0))
print('robot0 joint travel over steps 0-25, target mean (rad):', (tg['obs'][:, 25, 19:26] - tg['obs'][:, 0, 19:26]).mean(0))
print('robot0 joint travel over steps 0-13, target mean (rad):', (tg['obs'][:, 13, 19:26] - tg['obs'][:, 0, 19:26]).mean(0))

# 3) command profile on the reach: median raw per joint over time (train), and joint speed train vs target
R3 = raw_tr.reshape(100, 500, 16); R3t = raw_tg.reshape(20, 500, 16)
print('step | median raw robot0 joints 0-6 (train) | median |v| joint1 train, target | grip-handle0 distance cm train, target')
for t in [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 35, 40]:
    print('%3d | %s | %.3f %.3f | %.1f %.1f' % (t, np.round(np.median(R3[:, t, :7], 0), 2), np.median(np.abs(tr['obs'][:, t, 41])), np.median(np.abs(tg['obs'][:, t, 41])),
          np.median(np.linalg.norm(tr['obs'][:, t, 13:16], axis=-1)) * 100, np.median(np.linalg.norm(tg['obs'][:, t, 13:16], axis=-1)) * 100))
```