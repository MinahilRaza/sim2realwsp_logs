HYPOTHESIS: The target environment delays all 8 action channels (gripper included) by 2 control steps, and the arm servo is about half as stiff. The policy's fast derivative feedback (on finger velocity, joint velocity and acceleration) was tuned for an immediate response. Under the delay it becomes an oscillating relay loop, most visibly on the gripper, where only sign(a7) matters. The fingers swing partly closed during the approach and the hand arrives misaligned.

A simple linear finger model fits poorly (R² ≈ 0.76-0.85). The fingers are force-limited and touch the carton before the formal grasp flag, so I won't rely on a detailed gripper model. One structural point holds regardless: the gripper integrates sign(a7). Scaling the a7 output therefore cannot change anything, and the only lever is which inputs decide the sign of a7. In training a7 hovers near 0 during the approach, held there by fast feedback, and the net opening comes from the sign duty cycle. A delayed relay loop around a near-zero operating point necessarily oscillates. So the candidate repair is to weaken the fast derivative pathways, so that the open/close decision rests on slow, position-like inputs. I'll check this counterfactually on recorded states, scaling the normalised joint_acc, joint_vel and gripper_qvel inputs by s ∈ {1, 0.5, 0.25, 0} together and separately. I'll measure (i) the fraction of far-approach steps (hand more than 8 cm from the carton, before the grasp) with a7 > 0 (wrong closing commands) and (ii) the fraction of steps with a7 > 0 in the 6 steps after the training grasp onset (the closing should survive). A good edit keeps (i) low and (ii) high in both environments.

```python
def a7_stats(obs, act, pf, Wd, scales):
    o = obs.reshape(-1,64); x = normalize(o).copy()
    for g, s in scales.items(): x[:, OBS_FIELDS[g]] *= s
    a = np.clip(fwd_x(Wd, x), -1, 1).reshape(obs.shape[0], obs.shape[1], 8)
    d = np.linalg.norm(obs[:,:,7:10]-obs[:,:,49:52], axis=-1)
    far = np.zeros(d.shape, bool); near_g = np.zeros(d.shape, bool)
    for e in range(obs.shape[0]):
        g = pf[e,1] if pf[e,1]>=0 else 500
        far[e, :g] = d[e,:g] > 0.08
        if pf[e,1]>=0: near_g[e, max(g-1,0):g+5] = True
    return (a[...,7][far] > 0).mean(), (a[...,7][near_g] > 0).mean() if near_g.any() else np.nan, a
der = ['joint_acc','joint_vel','gripper_qvel']
print('scale-set                      train: far a7>0 | at-grasp a7>0     target: far a7>0 | at-grasp a7>0')
for nm, sc in [('orig', {}), ('all 0.5', {g:0.5 for g in der}), ('all 0.25', {g:0.25 for g in der}), ('all 0', {g:0 for g in der}),
               ('gqvel 0', {'gripper_qvel':0}), ('acc 0', {'joint_acc':0}), ('acc 0.5,vel 0.5', {'joint_acc':0.5,'joint_vel':0.5})]:
    f1, g1, _ = a7_stats(obs_tr[:50], act_tr[:50], tr['phase_first_step'][:50], W, sc)
    f2, g2, _ = a7_stats(obs_tg, act_tg, tg['phase_first_step'], W, sc)
    print(f'{nm:28s}   {f1:.3f} | {g1:.3f}              {f2:.3f} | {g2:.3f}')
```