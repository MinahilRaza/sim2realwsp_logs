HYPOTHESIS: unknown

The first divergences are at numerical precision (max abs ≈ 0 at 4 decimals in joint_acc), so they are probably float noise, not the real environment difference. I will check (a) whether the recorded actions equal policy_act(obs) in both environments (to confirm the actor is deterministic and the data is consistent with the given weights), and (b) where the trajectories diverge substantially (e.g. >1 mm in eef_pos or cube_pos, or in gripper_qpos), and which field diverges first at a meaningful magnitude. That will indicate whether the difference is in arm dynamics, gripper, or cube behaviour.

```python
W = current_weights()
for name, R in [('train', tr), ('target', tg)]:
    O = R['obs'].reshape(-1,60); A = R['actions'].reshape(-1,8)
    pred = policy_act(W, O)
    print(name, 'max |pred-act|', np.abs(pred-A).max(), 'mean', np.abs(pred-A).mean())
# meaningful divergence
for i in range(20):
    out = []
    for k in ['cube_pos','eef_pos','gripper_qpos','joint_pos','joint_vel']:
        d = np.abs(otr[i][:,OBS_FIELDS[k]]-otg[i][:,OBS_FIELDS[k]]).max(axis=1)
        thr = 1e-3
        t = np.argmax(d>thr) if (d>thr).any() else -1
        out.append(f'{k}@{t}')
    print(i, out)
```