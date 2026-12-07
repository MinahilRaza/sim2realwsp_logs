HYPOTHESIS: The target cube is larger (half side about 2.4-2.5 cm against 2.0-2.2 cm), and the policy closes the gripper too early and too high relative to the larger cube (or its fingers hit the taller cube during descent), giving a shallow, insecure grasp that sits lower in the hand and slips or fails.

In target episode 2 the approach is identical to training until about t=70. Then at t=80 the end effector is at 0.857 m (training: 0.851 m), the fingers are already closing with the grip site still 3.2 cm above the cube centre, and the cube has been nudged. In training the gripper closes only when the grip site is about 1.0-1.7 cm above the cube centre. The target grasp therefore catches only the top of the cube or misses, and the policy then cycles through re-grasp attempts without recovering. I need to know which comes first: a collision of the fingers with the taller, wider cube, or the gripper command switching to close because of the inputs the policy reads. I will print steps 70-100 at single-step resolution for episode 2 in both environments, then compute for all matched episodes the grip-site height above the cube centre and above the table at the moment the close command first goes positive. If the close command leads the contact and happens at a similar eef height above the table in both environments, the trigger is keyed to absolute height and not to the cube's actual top, which would be the internal cause to fix.

```python
def fine(o, a, label, t0, t1):
    print(label)
    print('   t  cube_x  cube_y  cube_z  eef_z   g2c_x   g2c_y   g2c_z   open    fv0     fv1    a7    a1    a3    a5   jv1    jv3')
    for t in range(t0, t1):
        print('  %3d  %+.4f %+.4f %.4f %.4f %+.4f %+.4f %+.4f %.4f %+.4f %+.4f %+.2f %+.2f %+.2f %+.2f %+.3f %+.3f' % (
            t, o[t, 0], o[t, 1], o[t, 2], o[t, 47], o[t, 7], o[t, 8], o[t, 9], o[t, 56] - o[t, 57], o[t, 58], o[t, 59], a[t, 7], a[t, 1], a[t, 3], a[t, 5], o[t, 32], o[t, 34]))

fine(tr['obs'][2], tr['actions'][2], '--- TRAIN ep 2', 72, 98)
fine(tg['obs'][2], tg['actions'][2], '--- TARGET ep 2', 72, 98)

# closing moment statistics for all episodes
def close_stats(o, a):
    out = []
    for e in range(o.shape[0]):
        # first step after t=30 where a7 > 0
        idx = np.where(a[e, 30:, 7] > 0)[0]
        if len(idx) == 0:
            out.append([np.nan] * 8); continue
        t = idx[0] + 30
        # first step where cube moved > 0.5 mm from its resting pose
        rest = np.median(o[e, 20:40, 0:3], 0)
        mv = np.where(np.linalg.norm(o[e, 30:, 0:3] - rest, axis=1) > 5e-4)[0]
        tm = mv[0] + 30 if len(mv) else -1
        out.append([t, o[e, t, 47], o[e, t, 9], o[e, t, 47] - 0.80, np.linalg.norm(o[e, t, 7:9]), np.linalg.norm(o[e, t, 7:10]), tm, o[e, t, 2] - 0.8])
    return np.array(out)

cs_tr = close_stats(tr['obs'], tr['actions'])
cs_tg = close_stats(tg['obs'], tg['actions'])
print('\nfirst close (a7>0): ep | t_tr eefz_tr g2cz_tr xy_tr tmove_tr | t_tg eefz_tg g2cz_tg xy_tg tmove_tg | succ_tr succ_tg')
for e in range(20):
    print('%2d | %3d %.4f %+.4f %.4f %3d | %3d %.4f %+.4f %.4f %3d | %d %d' % (e, cs_tr[e, 0], cs_tr[e, 1], cs_tr[e, 2], cs_tr[e, 4], cs_tr[e, 6], cs_tg[e, 0], cs_tg[e, 1], cs_tg[e, 2], cs_tg[e, 4], cs_tg[e, 6], tr['success'][e], tg['success'][e]))
print('train(100) mean: t %.1f eef_z %.4f g2c_z %.4f xy %.4f' % (np.nanmean(cs_tr[:, 0]), np.nanmean(cs_tr[:, 1]), np.nanmean(cs_tr[:, 2]), np.nanmean(cs_tr[:, 4])))
print('target(20) mean: t %.1f eef_z %.4f g2c_z %.4f xy %.4f' % (np.nanmean(cs_tg[:, 0]), np.nanmean(cs_tg[:, 1]), np.nanmean(cs_tg[:, 2]), np.nanmean(cs_tg[:, 4])))
```