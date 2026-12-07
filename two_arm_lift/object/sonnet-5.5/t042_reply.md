HYPOTHESIS: The target pot/table geometry differs: the pot centre starts 1.4 cm higher (z 0.884 vs 0.870), so the handles sit higher than the policy expects. Its arms then descend to the trained height and miss or only partly grasp the handles.

Run 41 showed the target failures mostly never grasp: grasp0 never held in 10 of 10 failures, and lift is almost never reached. Successes still lift, but their grasps are intermittent (g0 fraction often 0.2-0.3 vs 0.8-0.9 in training). The clearest physical difference is the pot's starting height: z = 0.884 m in target vs 0.870 m in training, identical across episodes. Next I'll work out whether the table is raised or the pot is scaled, from these measurements:
- handle height relative to pot centre;
- handle-to-handle separation (31 cm in training);
- where each gripper's z ends up relative to its handle (gripper_to_handle z) at grasp time, target vs training.

If handle separation and the handle-centre offset are unchanged and everything is shifted by +1.4 cm, it's a raised table. If the separation grows to about 37 cm, it's a scaled pot. Either way, the gripper-to-handle z error during the reach phase should show a persistent offset in target.

```python
def quat_to_mat(q):
    x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    R = np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                  2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                  2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],-1).reshape(q.shape[:-1]+(3,3))
    return R
for nm,D in [('train',tr),('target',tg)]:
    o = D['obs'][:,0]
    pp, q, h0, h1 = o[:,0:3], o[:,3:7], o[:,7:10], o[:,10:13]
    R = quat_to_mat(q)
    l0 = np.einsum('eji,ej->ei', R, h0-pp); l1 = np.einsum('eji,ej->ei', R, h1-pp)
    print(nm, 'pot z', pp[:,2].mean().round(4), pp[:,2].std().round(5),
          '| h0 local', l0.mean(0).round(4), '| h1 local', l1.mean(0).round(4),
          '| sep', np.linalg.norm(h0-h1,axis=1).mean().round(4),
          '| eef0 z', o[:,54+2].mean().round(4), 'eef1 z', o[:,104+2].mean().round(4))
# gripper-to-handle offsets near the attempted grasp: average over steps 25-60
for nm,D in [('train',tr),('target',tg)]:
    o = D['obs'][:,25:60]
    print(nm,'g0->h0 mean', o[...,13:16].mean((0,1)).round(4), 'g1->h1 mean', o[...,16:19].mean((0,1)).round(4))
# min pot z over episode & pot z at rest
print('target pot z min', tg['obs'][:,:,2].min().round(4), 'train pot z min', tr['obs'][:,:,2].min().round(4))
```