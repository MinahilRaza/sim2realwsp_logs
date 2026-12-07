HYPOTHESIS: the target gripper's finger actuation is ~3x slower (finger speed ~0.02 m/s vs ~0.06 m/s, i.e. a reduced gripper actuator speed/ramp), so the policy's timed close-then-lift sequence lifts before the fingers have closed on the carton and the grasp is missed.

The finger moves at a constant ~0.0207 m/s in the target under a sustained open command versus ~0.06 m/s in training, while arm joint tracking is unchanged — consistent with a smaller gripper actuation rate (the robosuite gripper ramps its position target at a fixed per-step speed). Now I need to see exactly how the failures unfold: for failed target episodes I will print the hand height, carton position, finger opening and gripper command around the attempted grasp to see whether the hand lifts before the fingers close, whether the carton is knocked over, and what the policy does afterwards (does it retry?).

```python
sl_eef=OBS_FIELDS['eef_pos']; sl_milk=OBS_FIELDS['milk_pos']
def show(e, t0, t1, step=3, envO=O_tg, envA=A_tg, lab='tg'):
    print(f'--- {lab} seed {seeds[e]} ---')
    print('  t | eef x y z | milk x y z | d_xy  dz | gq | cmd | grasp')
    for t in range(t0,t1,step):
        eef=envO[e,t,sl_eef]; m=envO[e,t,sl_milk]
        d=np.linalg.norm(eef[:2]-m[:2])
        g = tg['phases'][e,t,1] if lab=='tg' else tr['phases'][idx_tr[e],t,1]
        print(f'{t:3d} | {eef[0]:.3f} {eef[1]:.3f} {eef[2]:.3f} | {m[0]:.3f} {m[1]:.3f} {m[2]:.3f} | {d:.3f} {eef[2]-m[2]:+.3f} | {envO[e,t,60]:.4f} | {envA[e,t,7]:+.2f} | {int(g)}')
show(0, 40, 200, 4)
show(0, 40, 140, 4, O_tr, A_tr, 'tr')
```