HYPOTHESIS: unknown. Target success is 11/20 versus 18/20 for the matched training episodes, and target returns are lower even in the successful episodes, so something slows or blocks the task.

Target returns cluster around 150 (failures) and around 300 (successes, lower than the ~370 in training). That pattern suggests the door opens later, or some phase is slower or blocked. Next I'll compare per-episode timing across the matched episodes: when the eef reaches the handle, the maximum handle_qpos and when the handle passes the turned threshold, the maximum hinge_qpos and when the door first opens. I'll also check gripper behaviour. A failed phase (handle turning, door pulling, or grasping) will narrow down the environment difference.

```python
def phase_stats(D, E=None):
    O=D['obs']; E = E or O.shape[0]
    rows=[]
    for e in range(E):
        o=O[e]
        d=np.linalg.norm(o[:,10:13],axis=1)
        hq=o[:,13]; hin=o[:,6]
        t_reach = np.argmax(d<0.03) if (d<0.03).any() else -1
        t_turn = np.argmax(np.abs(hq)>0.6) if (np.abs(hq)>0.6).any() else -1
        t_open = np.argmax(hin>0.3) if (hin>0.3).any() else -1
        rows.append(dict(ep=e, succ=int(D['success'][e]), ret=round(float(D['episode_return'][e]),1), dmin=round(d.min(),3), t_reach=t_reach,
                         hq_max=round(np.abs(hq).max(),3), hq_sign=np.sign(hq[np.argmax(np.abs(hq))]), t_turn=t_turn, hin_max=round(hin.max(),3), hin_end=round(hin[-1],3), t_open=t_open,
                         grip_mean=round(D['actions'][e,:,7].mean(),2), gq_end=np.round(o[-1,60:62],3).tolist()))
    return pd.DataFrame(rows)
st_tr = phase_stats(tr, 20); st_tg = phase_stats(tg)
print(st_tr.to_string()); print(st_tg.to_string())
```