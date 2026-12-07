HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper (late for far cartons, and throttled by a width regulator for the others), so at the arm reversal the fingers are still well above carton width, the lifting hand tips the carton, and the release is late for the same reason.

The fully-open closing drive shows a clear dependence on carton position: for near cartons it turns positive about 21 steps before the reversal, for mid cartons about 18, but for far cartons (x > 0.146) only about 10 steps before, which leaves the slow fingers at roughly 62 mm at the reversal. The descent rate is the same in all groups (about 2.3-2.7 mm/step). So two things limit the target: far cartons start closing too late, and for the others the regulator holds the fingers back until the set point collapses in the last 6 steps. Before deciding to advance the close for far cartons I must check that it is physically possible, i.e. that the hand is already laterally over the carton 15-20 steps before the reversal and is not still sliding in sideways. I will tabulate the horizontal offset between grip site and carton, and the hand tilt, against steps-to-reversal for the three position groups. If far cartons are approached vertically like the others, earlier closing is safe; if they are approached diagonally, the arm would have to wait instead.

```python
def quat_rot_z(qv):   # third column of rotation matrix for quaternion (x,y,z,w): direction of the gripper z axis in world
    x, y, z, w = qv[:, 0], qv[:, 1], qv[:, 2], qv[:, 3]
    return np.c_[2*(x*z + w*y), 2*(y*z - w*x), 1 - 2*(x*x + y*y)]
rows = []
for _, r in ls_tr.iterrows():
    if r.t_rev < 50: continue
    e = int(r.ep); o = D['tr']['obs'][e]
    ts = np.arange(int(r.t_rev) - 45, int(r.t_rev) + 1)
    zax = quat_rot_z(o[ts, 52:56])
    hor = 1000*np.linalg.norm(o[ts, 49:51] - o[ts, 7:9], axis=1)
    for i, t in enumerate(ts):
        rows.append(dict(seed=int(r.seed), k=int(r.t_rev) - t, hor=hor[i], dxw=1000*(o[t, 49] - o[t, 7]), dyw=1000*(o[t, 50] - o[t, 8]),
                         tiltdeg=np.degrees(np.arccos(np.clip(-zax[i, 2], -1, 1))), mx=o[0, 7], rx=1000*o[t, 0], ry=1000*o[t, 1], rz=1000*o[t, 2]))
L = pd.DataFrame(rows); L['xg'] = pd.cut(L.mx, [-1, 0.06, 0.146, 1], labels=['near', 'mid', 'far'])
for col, nm in [('hor', 'horizontal distance grip site - carton centre (mm)'), ('dxw', 'world x offset hand - carton (mm)'), ('dyw', 'world y offset hand - carton (mm)'),
                ('tiltdeg', 'angle between gripper axis and straight down (deg)'), ('rx', 'carton in gripper frame x (mm)'), ('ry', 'carton in gripper frame y (mm)')]:
    print('\nmedian ' + nm); print(L.pivot_table(index='xg', columns='k', values=col, aggfunc='median', observed=True).iloc[:, ::3].round(0).to_string())
print('\nspread of gripper-frame y offset |ry| at k=15 and k=0 (p50, p90):', L[L.k == 15].ry.abs().quantile([.5, .9]).round(1).tolist(), L[L.k == 0].ry.abs().quantile([.5, .9]).round(1).tolist())
print('number of episodes per group:', L[L.k == 0].xg.value_counts().to_dict())
```