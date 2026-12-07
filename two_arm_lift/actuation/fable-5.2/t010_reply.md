HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment, so robot0 descends on its handle at up to 1.8 times the training speed and with 1.8 times the coast distance, bumps and rotates the pot before the grasp, lifts its side faster than robot1 and oscillates in the hold; the policy's commands do not supply the missing damping.

The last run shows that the reach is rate-limited by joint 1 in training: its command sits at about 3, far above the clip limit, for the first 25-30 steps, and the joint cruises at exactly 0.159 rad/s, whereas in the target it cruises at 0.29 rad/s and the grip site closes in about eight steps earlier. The lift also shows the asymmetry I predicted: handle0 is on average 2.0 cm higher than handle1 during target lifts against 1.1 cm in training, with a median maximum tilt of 14.5 degrees against 6.4. So saturated overspeed is real, and a linear velocity term cannot remove it in deep saturation; it only restores the response once the command comes back inside the clip range, which happens earlier with the term because the policy's command minus the damping term falls below the limit sooner. What I need to know now is which of the two effects causes the early bump: descending before the lateral alignment is finished (a timing problem that damping would not cure) or overshooting the handle height after the descent (a coasting problem that damping does cure). I will find, for each target episode, the first step at which the pot moves, and record where the grip site is relative to the handle at that moment, how fast it is still descending, and how the bump relates to the initial pot rotation. A bump with the grip site at or below handle height and still moving down, in episodes regardless of rotation, would point to overshoot; a bump with a large lateral offset remaining, mainly in strongly rotated episodes, would point to timing.

```python
def first_move(obs, thr_xy=0.0015, thr_yaw=0.7):
    dxy = np.linalg.norm(obs[:, 0:2] - obs[0, 0:2], axis=-1)
    dyaw = np.abs(yaw_from_quat(obs[:, 3:7]) - yaw_from_quat(obs[0, 3:7]))
    dz = np.abs(obs[:, 2] - obs[0, 2])
    mv = (dxy > thr_xy) | (dyaw > thr_yaw) | (dz > 0.0015)
    return int(np.argmax(mv)) if mv.any() else -1

yaw0 = yaw_from_quat(tg['obs'][:, 0, 3:7])
print('seed res | init yaw deg, handle0 lateral offset x cm | TARGET first pot move step: grip0->handle0 (x,y,z cm), eef0 z-vel cm/s, grip1->handle1 dist cm, finger0 qpos | TRAIN matched: step, grip0->handle0, eef0 z-vel, grip1 dist | grip0->handle0 z at target step 12 / train 12')
rows = []
for i in range(20):
    ot = tg['obs'][i]; orr = Ro[i]
    ft = first_move(ot); fr = first_move(orr)
    def desc(o, f):
        g = o[f, 13:16] * 100; vz = (o[f, 56] - o[f - 1, 56]) / 0.05 * 100
        return g, vz, np.linalg.norm(o[f, 16:19]) * 100, o[f, 65]
    gt, vzt, d1t, fqt = desc(ot, ft); gr, vzr, d1r, fqr = desc(orr, fr)
    rows.append([yaw0[i], ot[0, 13] * 100, ft, *gt, vzt, d1t, fr, *gr, vzr, d1r, succ_t[i]])
    print('%2d %s | %6.1f %6.1f | %3d: (%5.1f %5.1f %5.1f) vz %6.1f d1 %5.1f fq %.3f | %3d: (%5.1f %5.1f %5.1f) vz %6.1f d1 %5.1f | %.1f / %.1f' % (
        seeds_t[i], 'S' if succ_t[i] else 'F', yaw0[i], ot[0, 13] * 100, ft, *gt, vzt, d1t, fqt, fr, *gr, vzr, d1r, ot[12, 15] * 100, orr[12, 15] * 100))
rows = np.array(rows)
print('median first pot-move step: target %d, train matched %d' % (np.median(rows[:, 2]), np.median(rows[:, 8])))
print('corr(|init yaw|, early yaw change at step 30 in target): %.2f' % np.corrcoef(np.abs(yaw0), np.abs(yaw_t[:, 30] - yaw_t[:, 0]))[0, 1])
print('corr(|init yaw|, target failure): %.2f ; mean |init yaw| fail %.1f succ %.1f' % (np.corrcoef(np.abs(yaw0), ~succ_t)[0, 1], np.abs(yaw0[~succ_t]).mean(), np.abs(yaw0[succ_t]).mean()))

# vertical profile of the grip site relative to handle0 over time: median over episodes (cm) and descent speed
print('step | grip0->handle0 z cm: train med, target med | lateral |xy| cm: train, target | eef0 z speed cm/s: train, target | finger0 opening train, target')
for t in [0, 4, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 35, 40]:
    zt = np.median(tg['obs'][:, t, 15]) * 100; zr = np.median(Ro[:, t, 15]) * 100
    lt = np.median(np.linalg.norm(tg['obs'][:, t, 13:15], axis=-1)) * 100; lr = np.median(np.linalg.norm(Ro[:, t, 13:15], axis=-1)) * 100
    vt = np.median(tg['obs'][:, t + 1, 56] - tg['obs'][:, t, 56]) / 0.05 * 100; vr = np.median(Ro[:, t + 1, 56] - Ro[:, t, 56]) / 0.05 * 100
    print('%3d | %6.1f %6.1f | %5.1f %5.1f | %6.1f %6.1f | %.3f %.3f' % (t, zr, zt, lr, lt, vr, vt, np.median(Ro[:, t, 65]), np.median(tg['obs'][:, t, 65])))
```