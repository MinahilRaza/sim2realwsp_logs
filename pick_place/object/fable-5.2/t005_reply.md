HYPOTHESIS: The target carton is physically smaller (resting centre 6.2 cm above the floor instead of 8.1 cm, and fingers close to a gap of about 3.8 cm instead of 4.6 cm when holding it), so the policy's learned grasp geometry — hand height relative to the reported carton centre and the finger opening it expects — no longer matches, and the grasp is missed or lost.

The carton centre reading is consistent with eef_pos and milk_to_eef_pos in both environments, so this is not a sensor offset; the finger positions during grasp (0.018/-0.020 versus 0.023/-0.023) show the carton is also narrower, so the object is a scaled-down carton (roughly 0.77-0.8 times). During grasp the hand sits only 1.4 cm above the carton centre in the target environment versus 4.3 cm in training. I now want to see how the failures unfold: for several failed target episodes and their matched training episodes I will print a timeline of hand position relative to the carton, carton height and tilt, gripper command and finger positions, to see whether the hand knocks the carton over, closes at the wrong height, or fails to lift.

```python
def tilt(q):
    # angle between carton z axis and world z
    R = Rot.from_quat(q)
    zax = R.apply(np.array([0, 0, 1.0]))
    return np.degrees(np.arccos(np.clip(zax[..., 2], -1, 1)))
def timeline(obs, act, ph, e, steps):
    print(' t   eef(x,y,z)            milk(x,y,z)           tilt  rel(gripper frame)     a_grip  qpos          phases(r,g,l,c,p,b)')
    for t in steps:
        o = obs[e, t]
        print(f'{t:4d} {o[49:52]} {o[7:10]} {tilt(o[10:14]):5.1f} {o[0:3]} {act[e, t, 7]:6.2f} {o[60:62]} {ph[e, t].astype(int)}')
steps = list(range(0, 200, 8)) + list(range(200, 500, 30))
for i in [1, 4]:
    s = seeds[i]
    print('=== TARGET ep', i, 'seed', s, 'success', tg['success'][i])
    timeline(obs_tg, act_tg, ph_tg, i, steps)
    print('=== TRAIN seed', s, 'success', tr['success'][s])
    timeline(obs_tr, act_tr, ph_tr, s, steps)
```