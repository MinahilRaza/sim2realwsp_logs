HYPOTHESIS: unknown. The target failures cluster around grasp and lift: grasp is later, lift is missing or late, and several episodes grasp but never lift. This may be a change in object properties (mass or friction) or in arm or gripper dynamics.

In the target, grasp onset is generally later than in the matched training episodes (e.g. seed 1: 156 vs 103; seed 2: 179 vs 53), and failures often have reach without grasp, or grasp without lift or carry. Before any contact, the carton is untouched, so the first steps isolate arm dynamics. Next I'll check whether matched episodes start identically (carton pose, joints). I'll also check whether the same actions produce the same joint motion, and whether the gripper closes at the same rate. A mismatch in joint response to actions would indicate a dynamics change, such as controller gain, damping or arm mass. A mismatch only after contact would point to the carton (mass or friction).

```python
o_tr = tr['obs'][idx]; o_tg = tg['obs']; a_tr = tr['actions'][idx]; a_tg = tg['actions']
F = OBS_FIELDS
print('init milk pos diff', np.abs(o_tr[:,0,F['milk_pos']]-o_tg[:,0,F['milk_pos']]).max())
print('init joint diff', np.abs(o_tr[:,0,F['joint_pos']]-o_tg[:,0,F['joint_pos']]).max())
print('init full obs diff', np.abs(o_tr[:,0]-o_tg[:,0]).max(axis=0).round(4))
# first step where trajectories diverge
for e in range(20):
    d = np.abs(o_tr[e]-o_tg[e]).max(axis=1)
    da = np.abs(a_tr[e]-a_tg[e]).max(axis=1)
    print(tg['seed'][e], 'obs diverge step', np.argmax(d>1e-4), 'act diverge', np.argmax(da>1e-4), 'd[1..4]', d[1:5].round(4))
```