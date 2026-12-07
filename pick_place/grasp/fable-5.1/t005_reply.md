HYPOTHESIS: the target environment's gripper fingers move much more slowly (lower actuator speed/gain), so the policy's timed grasp sequence closes the fingers too late relative to its lift/carry timing and the carton is not grasped.

The arm joints respond to actions essentially identically in both environments (same joint displacements per step), but the gripper fingers do not: with the same open command the training fingers reach ~0.06 m/s within 4 steps while the target fingers move at ~0.015 m/s. I will now quantify the finger dynamics over whole episodes (max finger speed, time to close after the first close command) in both environments, and check whether the arm dynamics stay identical later (e.g. when lifting), to make sure the gripper speed is the only change.

```python
gv_tr = np.abs(tr['obs'][:,:,sl_gv]).max(axis=(1,2)); gv_tg = np.abs(tg['obs'][:,:,sl_gv]).max(axis=(1,2))
print('max |gripper_qvel| train: median %.4f  range %.4f-%.4f' % (np.median(gv_tr), gv_tr.min(), gv_tr.max()))
print('max |gripper_qvel| target: median %.4f  range %.4f-%.4f' % (np.median(gv_tg), gv_tg.min(), gv_tg.max()))
# gripper qpos range
print('gripper_qpos[0] range train', tr['obs'][:,:,60].min(), tr['obs'][:,:,60].max())
print('gripper_qpos[0] range target', tg['obs'][:,:,60].min(), tg['obs'][:,:,60].max())
# time series for a few matched episodes: gripper command and qpos
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, axes = plt.subplots(4,5, figsize=(22,13))
for e in range(20):
    ax = axes.flat[e]
    ax.plot(O_tr[e,:250,60], 'b', label='train q')
    ax.plot(O_tg[e,:250,60], 'r', label='target q')
    ax.plot(0.02+0.02*A_tr[e,:250,7], 'b--', alpha=0.4, label='train cmd')
    ax.plot(0.02+0.02*A_tg[e,:250,7], 'r--', alpha=0.4, label='target cmd')
    ax.set_title(f'seed {seeds[e]} tr:{"S" if tr["success"][idx_tr[e]] else "F"} tg:{"S" if tg["success"][e] else "F"}')
axes.flat[0].legend()
plt.tight_layout(); plt.savefig('/work/gripper.png', dpi=70)
# step response: after first sustained close command, how many steps until qpos < 0.01?
def close_latency(O, A):
    res=[]
    for e in range(O.shape[0]):
        cmd = A[e,:,7]
        # first step where cmd>0.5 and stays for 5 steps
        idx=None
        for t in range(len(cmd)-5):
            if (cmd[t:t+5]>0.5).all(): idx=t; break
        if idx is None: res.append((-1,-1)); continue
        q=O[e,:,60]
        tt = np.where(q[idx:]<0.012)[0]
        res.append((idx, tt[0] if len(tt) else -1))
    return np.array(res)
print('train close latency', close_latency(tr['obs'][idx_tr], A_tr)[:,1])
print('target close latency', close_latency(tg['obs'], A_tg)[:,1])
```