HYPOTHESIS: the target's contact physics changes what the policy sees in the first steps after contact, mainly in the transient channels (joint_acc, joint_vel) and in cube tilt. The policy then reacts with a7 and arm actions that differ from training.

The crash was my own bookkeeping error. The variable `rows` was overwritten by a later block (the asymmetry analysis), so `t0s` held strings. I'll recompute each episode's divergence onset (first step where the maximum normalised difference exceeds 0.05) from the arrays, and rerun the group-swap attribution unchanged.

```python
t0s = {}
for e in range(20):
    m = np.array([np.abs(normalize(TG_O[e,t])-normalize(TR_O[e,t])).max() for t in range(300)])
    t0s[e] = int(np.where(m>0.05)[0][0])
print('onsets', [t0s[e] for e in range(20)])
groups_all = ['cube_pos','cube_quat','gripper_to_cube_pos','joint_pos','joint_pos_cos','joint_pos_sin','joint_vel','joint_acc','eef_pos','eef_quat','eef_quat_site','gripper_qpos','gripper_qvel']
pairs=[(e,t) for e in range(20) for t in range(t0s[e], min(t0s[e]+10, 499))]
xo = np.array([normalize(TR_O[e,t]) for e,t in pairs]); xg = np.array([normalize(TG_O[e,t]) for e,t in pairs])
a_tr_, _, _ = act_x(xo); a_tg_, _, _ = act_x(xg)
print('pairs', len(pairs), 'mean |a7 diff|', np.abs(a_tg_-a_tr_)[:,7].mean().round(3), ' mean|arm diff|', np.abs(a_tg_-a_tr_)[:,:7].mean().round(3))
attr={}
for g in groups_all:
    x2 = xo.copy(); x2[:,OBS_FIELDS[g]] = xg[:,OBS_FIELDS[g]]
    a2,_,_ = act_x(x2)
    attr[g] = (np.abs(a2-a_tr_)[:,7].mean(), np.abs(a2-a_tr_)[:,:7].mean(), (a2-a_tr_)[:,7].mean())
for g,v in sorted(attr.items(), key=lambda kv:-kv[1][0]):
    print(f'{g:22s} swap-only: |da7| {v[0]:.3f}  |da arm| {v[1]:.3f}  signed da7 {v[2]:+.3f}')
fine = [(f'jacc{i}',[38+i]) for i in range(7)] + [(f'jvel{i}',[31+i]) for i in range(7)] + [(f'cq{i}',[3+i]) for i in range(4)] + [('g2c',[7,8,9]),('cube_pos',[0,1,2])]
out=[]
for nm_,idx in fine:
    x2 = xo.copy(); x2[:,idx] = xg[:,idx]; a2,_,_=act_x(x2)
    out.append(f'{nm_}:{np.abs(a2-a_tr_)[:,7].mean():.3f}/{np.abs(a2-a_tr_)[:,:7].mean():.3f}')
print(' '.join(out))
# keep-only test: tg obs for dynamic channels only (joint_vel + joint_acc) vs everything else
x2 = xo.copy(); sl = np.r_[31:45]; x2[:,sl] = xg[:,sl]; a2,_,_=act_x(x2)
print('only jvel+jacc from target: |da7| %.3f |da arm| %.3f'%(np.abs(a2-a_tr_)[:,7].mean(), np.abs(a2-a_tr_)[:,:7].mean()))
x2 = xg.copy(); x2[:,sl] = xo[:,sl]; a2,_,_=act_x(x2)
print('target obs but jvel+jacc from train: |da7 vs tg| %.3f |da arm| %.3f'%(np.abs(a2-a_tg_)[:,7].mean(), np.abs(a2-a_tg_)[:,:7].mean()))
```