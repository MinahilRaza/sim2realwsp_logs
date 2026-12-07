HYPOTHESIS: The target door's handle has different geometry or contact properties from the training one (possibly smaller or thinner), so the gripper meets and holds it differently, loses its grip partway through the turn, and the handle springs back before the latch releases.

Run 3 shows that the first divergence in every matched episode is in joint accelerations, i.e. a contact event. In episode 0 the training arm hits something at t=19, 11 cm from the handle site: the handle is deflected to -0.065 rad and the arm is blocked. The target arm passes through the same place with no contact at all, so there is a geometric or contact difference at the door, not a sensor or actuator change. A second clue is the finger opening: in training the fingers hold at about 0.025-0.036 m while turning, whereas in target they are at about 0.010-0.022 m and sometimes fully closed. I will now reconstruct the door frame from door_pos and handle_pos, check that the kinematic relations (handle site circle against handle_qpos, door_pos against hinge_qpos) match between environments, and compare where the gripper sits relative to the handle during turning. If the kinematics match but the eef-relative-to-handle offset and finger opening differ, that confirms a handle geometry or contact change.

```python
def R_to_door(d, i):
    # door-fixed frame from t=0: horizontal direction door_pos -> handle_pos
    o = d['obs'][i, 0]
    v = o[3:6] - o[0:3]
    yaw = np.arctan2(v[1], v[0])
    c, s = np.cos(-yaw), np.sin(-yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), yaw, v

# 1) fixed geometry: |handle - door| at t=0 and yaw distribution
for name, d, n in [('train', tr, 100), ('target', tg, 20)]:
    vs = np.array([R_to_door(d, i)[2] for i in range(n)])
    yaws = np.array([R_to_door(d, i)[1] for i in range(n)])
    print(name, 'horiz |handle-door| mean %.5f std %.6f, dz mean %.5f std %.6f, yaw range [%.3f, %.3f]' % (
        np.linalg.norm(vs[:, :2], axis=1).mean(), np.linalg.norm(vs[:, :2], axis=1).std(), vs[:, 2].mean(), vs[:, 2].std(), yaws.min(), yaws.max()))

# 2) handle site motion vs handle_qpos, in the t=0 door frame, only while hinge ~ 0
def site_curve(d, n):
    out = []
    for i in range(n):
        R, yaw, v = R_to_door(d, i)
        o = d['obs'][i]
        m = np.abs(o[:, 6]) < 0.002
        rel = (o[m, 3:6] - o[0, 3:6]) @ R.T   # displacement of handle site in door frame
        out.append(np.c_[o[m, 13], rel])
    return np.concatenate(out)
ctr = site_curve(tr, 100); ctg = site_curve(tg, 20)
print('\nhandle site displacement (door frame x=door->handle dir, y, z) binned by handle_qpos')
bins = np.linspace(-0.1, 1.6, 18)
for lo, hi in zip(bins[:-1], bins[1:]):
    a = ctr[(ctr[:, 0] >= lo) & (ctr[:, 0] < hi)]; b = ctg[(ctg[:, 0] >= lo) & (ctg[:, 0] < hi)]
    sa = a[:, 1:].mean(0) if len(a) else np.full(3, np.nan); sb = b[:, 1:].mean(0) if len(b) else np.full(3, np.nan)
    print(f'q in [{lo:5.2f},{hi:5.2f}) n={len(a):5d}/{len(b):5d}  train {sa}  target {sb}')

# 3) door_pos motion vs hinge
def door_curve(d, n):
    out = []
    for i in range(n):
        R, yaw, v = R_to_door(d, i)
        o = d['obs'][i]
        rel = (o[:, 0:3] - o[0, 0:3]) @ R.T
        out.append(np.c_[o[:, 6], rel])
    return np.concatenate(out)
dtr = door_curve(tr, 100); dtg = door_curve(tg, 20)
print('\ndoor_pos displacement vs hinge_qpos')
for lo, hi in zip(np.linspace(0, 0.4, 9)[:-1], np.linspace(0, 0.4, 9)[1:]):
    a = dtr[(dtr[:, 0] >= lo) & (dtr[:, 0] < hi)]; b = dtg[(dtg[:, 0] >= lo) & (dtg[:, 0] < hi)]
    sa = a[:, 1:].mean(0) if len(a) else np.full(3, np.nan); sb = b[:, 1:].mean(0) if len(b) else np.full(3, np.nan)
    print(f'hinge in [{lo:5.2f},{hi:5.2f}) n={len(a):5d}/{len(b):5d}  train {sa}  target {sb}')
```