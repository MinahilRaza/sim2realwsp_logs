HYPOTHESIS: The robot command path (10 Hz SDK trajectory commands of 0.2 s duration to an extrapolated reference, plus real-arm latency) produces different lag and tracking dynamics than training, so the policy reaches the goal but cannot hold it: it oscillates or drifts out.

The observation fields are as documented: hist5 is the current frame, with err5 (5×(goal − tip)) and tip_vel. Now I will compute the distance and fingertip-speed traces for every rollout. For training rollouts 0–3 and all 20 target rollouts I will print the minimum distance and when it occurs, the fraction of post-approach steps that are `holding`, and the mean and max distance and speed after the first `near`. I will also print a coarse 0.5 s timeline of distance and speed for a few target rollouts. A small mean distance with speed bursts in the target would confirm oscillation. A monotonic increase in distance would point to drift instead.

```python
def dist_speed(D, e):
    L = int(D['length'][e]); o = D['obs'][e,:L]
    d = np.linalg.norm(o[:, F['hist5_err5']]/5, axis=1)
    v = np.linalg.norm(o[:, F['hist5_tip_vel']], axis=1)
    return d, v
def summary(D, e, name):
    d, v = dist_speed(D, e); L=len(d)
    n0 = np.argmax(d<0.05) if (d<0.05).any() else -1
    s = f"{name}{e:3d} g{D['goal_id'][e]:2d} L{L:4d} dmin {d.min():.3f}@{d.argmin():4d} near0 {n0:4d}"
    if n0>=0:
        dd, vv = d[n0:], v[n0:]
        hold = (dd<0.05)&(vv<0.2)
        s += f" | after near: hold frac {hold.mean():.2f} d mean {dd.mean():.3f} max {dd.max():.3f} v mean {vv.mean():.3f} max {vv.max():.3f}"
        s += f" | last100: d {d[-100:].mean():.3f}/{d[-100:].max():.3f} v {v[-100:].mean():.3f}/{v[-100:].max():.3f}"
    return s
for e in range(8): print(summary(tr, e, 'TR'))
for e in range(20): print(summary(tg, e, 'TG'))
```