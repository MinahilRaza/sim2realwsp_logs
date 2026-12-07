HYPOTHESIS: robot0's gripper is about 2x slower in the target. The policy's arm motion after a close command is timed for the fast gripper, so robot0's arm starts its lift/withdraw motion while the fingers are still closing and misses or mis-grips the handle.

The "approach to handle centre" metric is not meaningful: the gripper holds the outer bar about 5 cm from the loop centre, so it reads negative even in training. The vertical drive is more informative. On target mid-close states the original network already lifts less (dz 1.2e-5) than on training mid-close states (6.6e-5), and the velocity rescale lowers it further (-7.3e-5 at k = 1.8). The pooled averages hide the timing, though. I will look at the critical moments directly. In seed 72 (steps 28-48) and seed 65 (steps 44-64), I will compute robot0's predicted grip-site motion (xyz per step, from the fitted action map), first for the recorded target actions, then for the training twin's actions at the same steps, then with the velocity rescale k = 1.8. That shows whether the withdrawal comes from robot0's own commanded motion and whether the rescale holds the arm still until the fingers have closed.

```python
def traj_cmp(s, t0, t1, Wk):
    e=list(seeds_tg).index(s)
    ot=tg['obs'][e,t0:t1]; at=tg['actions'][e,t0:t1]; atr=tr['actions'][s,t0:t1]; otr=tr['obs'][s,t0:t1]
    ak=np.asarray(policy_act(Wk,ot))
    rows=[]
    for i,t in enumerate(range(t0,t1)):
        rows.append(dict(t=t, g0=ot[i,65]-ot[i,66], v0=ot[i,67], d0=np.linalg.norm(ot[i,13:16]),
                         de_tg=np.round(A0@at[i,0:7]*1e3,2), de_k=np.round(A0@ak[i,0:7]*1e3,2), g0_tr=otr[i,65]-otr[i,66], de_tr=np.round(A0@atr[i,0:7]*1e3,2),
                         a7=at[i,7], a7k=ak[i,7]))
    return pd.DataFrame(rows).round(4)
W18 = edit_vel(W,1.8)
print(traj_cmp(72,28,50,W18).to_string())
print(traj_cmp(65,42,64,W18).to_string())
```