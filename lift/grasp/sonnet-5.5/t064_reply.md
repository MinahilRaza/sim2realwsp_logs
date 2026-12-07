HYPOTHESIS: the target's contact physics changes what the policy sees in the first steps after contact, mainly in the transient channels (joint_acc, joint_vel) and in cube tilt. The policy then reacts with a7 and arm actions that differ from training. Zeroing cube_quat x and y wakes the arm in the stuck states, but a7 stays positive in 4 of 5, so tilt is one factor, not the whole story. Ep 6 has no tilt at all (max |q_xy| = 0.1σ), so its early close comes from another channel.

To attribute the divergence between environments directly, I'll take the matched pairs at the first 10 steps after each divergence. For each input group I'll replace the train observation by the target value of only that group and measure how much a7 and the arm actions change. That tells me which input channels carry the environment difference into the actions.

```python
groups_all = ['cube_pos','cube_quat','gripper_to_cube_pos','joint_pos','joint_pos_cos','joint_pos_sin','joint_vel','joint_acc','eef_pos','eef_quat','eef_quat_site','gripper_qpos','gripper_qvel']
# divergence onset per episode: first t with max normalized diff > 0.05 (from earlier: stored in rows list)
t0s = {r[0]: r[1] for r in rows}
attr = {g: [] for g in groups_all}; tot=[]; tot_arm=[]; attr_arm={g: [] for g in groups_all}
pairs=[]
for e in range(20):
    for t in range(t0s[e], min(t0s[e]+10, 499)):
        pairs.append((e,t))
xo = np.array([normalize(TR_O[e,t]) for e,t in pairs]); xg = np.array([normalize(TG_O[e,t]) for e,t in pairs])
a_tr_, _, _ = act_x(xo); a_tg_, _, _ = act_x(xg)
print('pairs', len(pairs), 'mean |a7 diff|', np.abs(a_tg_-a_tr_)[:,7].mean().round(3), ' mean|arm diff|', np.abs(a_tg_-a_tr_)[:,:7].mean().round(3))
for g in groups_all:
    x2 = xo.copy(); x2[:,OBS_FIELDS[g]] = xg[:,OBS_FIELDS[g]]
    a2,_,_ = act_x(x2)
    attr[g] = (np.abs(a2-a_tr_)[:,7].mean(), np.abs(a2-a_tr_)[:,:7].mean(), (a2-a_tr_)[:,7].mean())
for g,v in sorted(attr.items(), key=lambda kv:-kv[1][0]):
    print(f'{g:22s} swap-only: |da7| {v[0]:.3f}  |da arm| {v[1]:.3f}  signed da7 {v[2]:+.3f}')
# finer: joint_vel / joint_acc per joint, cube_quat per comp
fine = [(f'joint_acc[{i}]',[38+i]) for i in range(7)] + [(f'joint_vel[{i}]',[31+i]) for i in range(7)] + [(f'cube_quat[{i}]',[3+i]) for i in range(4)] + [('g2c',[7,8,9]),('cube_pos',[0,1,2])]
for nm_,idx in fine:
    x2 = xo.copy(); x2[:,idx] = xg[:,idx]; a2,_,_=act_x(x2)
    print(f'{nm_:16s} |da7| {np.abs(a2-a_tr_)[:,7].mean():.3f} |da arm| {np.abs(a2-a_tr_)[:,:7].mean():.3f}', end=' ;  ')
print()
```