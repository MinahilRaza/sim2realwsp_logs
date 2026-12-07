HYPOTHESIS: unknown (early divergence is tiny and in joint_vel/gripper fields, suggesting altered dynamics—e.g. actuator/joint response or handle/door stiffness—rather than a changed observation)

The observations diverge within 2–5 steps by tiny amounts in joint velocities and gripper finger positions, i.e. the response to identical actions differs slightly, so the target environment has different dynamics. To determine which part, I will summarize task phases per episode in both environments: when the gripper reaches the handle, when the handle gets turned (handle_qpos), when the hinge starts opening, the final hinge angle, and reward composition. The failing target episodes (1, 5, 14) should reveal which phase breaks.

```python
def phases(obs, rew):
    E = obs.shape[0]
    rows=[]
    for e in range(E):
        o = obs[e]
        d = np.linalg.norm(o[:,10:13],axis=1)
        hq = o[:,13]; hinge = o[:,6]
        t_reach = np.argmax(d<0.05) if (d<0.05).any() else -1
        t_turn = np.argmax(np.abs(hq)>0.5) if (np.abs(hq)>0.5).any() else -1
        t_open = np.argmax(hinge>0.3) if (hinge>0.3).any() else -1
        rows.append(dict(t_reach=t_reach, t_turn=t_turn, t_open=t_open, max_handle=np.abs(hq).max(), final_hinge=hinge[-1], max_hinge=hinge.max(), min_d=d.min(), ret=rew[e].sum()))
    return pd.DataFrame(rows)
ptr = phases(tr['obs'][:20], tr['rewards'][:20]); ptg = phases(tg['obs'], tg['rewards'])
pd.set_option('display.width',250)
print(pd.concat([ptr.add_suffix('_tr'), ptg.add_suffix('_tg')],axis=1)[['t_reach_tr','t_reach_tg','t_turn_tr','t_turn_tg','t_open_tr','t_open_tg','max_handle_tr','max_handle_tg','final_hinge_tr','final_hinge_tg','max_hinge_tg','min_d_tr','min_d_tg']].round(3))
```