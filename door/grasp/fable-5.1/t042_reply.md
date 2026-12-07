HYPOTHESIS: unknown (the target environment has slightly different dynamics—divergence appears within 2–5 steps in gripper velocity/joint acceleration—but I have not yet identified which physical parameter changed)

Target success is 17/20 (85%) vs 94% in training, with three catastrophic target failures (episodes 1, 5, 14: returns 192, 86, 127) and one degraded one (ep 7). Matched trajectories diverge already at step 2–5 in gripper_qvel and joint_acc, i.e. the physics differs from the first steps, not just the initial state. I now trace the task phases in matched episodes: handle angle, hinge angle, grip distance and gripper opening over time, to see where target episodes depart (handle turn too slow? door heavier? gripper slips?). I'll print per-episode phase timings (reach, handle turned, door opening) for train vs target and look at the failing ones in detail.

```python
def phases(obs):
    d = np.linalg.norm(obs[:,10:13],axis=1)
    hq = obs[:,13]; hz = obs[:,6]
    t_reach = int(np.argmax(d<0.03)) if (d<0.03).any() else -1
    t_turn = int(np.argmax(np.abs(hq)>0.5)) if (np.abs(hq)>0.5).any() else -1
    t_open = int(np.argmax(hz>0.3)) if (hz>0.3).any() else -1
    return t_reach, t_turn, t_open, np.abs(hq).max(), hz.max(), d.min(), hz[-1]
print("ep | train: reach turn open maxhq maxhz | target: reach turn open maxhq maxhz hz_end")
for i in range(20):
    a = phases(O_tr[i]); b = phases(O_tg[i])
    print(f"{i:2d} | {a[0]:3d} {a[1]:3d} {a[2]:3d} {a[3]:.2f} {a[4]:.2f} | {b[0]:3d} {b[1]:3d} {b[2]:3d} {b[3]:.2f} {b[4]:.2f} {b[6]:.2f}")
# gripper open/close over time
print("gripper action mean per phase: train", tr['actions'][:20,:,7].mean(), "target", tg['actions'][:,:,7].mean())
```