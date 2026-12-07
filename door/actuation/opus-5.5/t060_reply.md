HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50, critically damped) plus about 2 steps of action latency. The arm still sweeps its learned turning path at about 0.75 times training speed but presses on the lever with only about half the force, so the hand slides ahead of the lever, the posture leads the handle, and the policy reads that lead as turn completion and stops pushing before the latch.

The last block crashed because the variable `d` (the handle-site motion per radian from run 47) was later overwritten by the plant delay in run 49. No result was lost, so I recompute the lever-tip direction from the data under a new name and rerun the same comparison.

As planned, the comparison projects the commanded end-effector acceleration, which is proportional to contact force, onto the lever's motion direction at recorded turn states. It does this for training, target-original and target with each candidate edit. If an edit restores the useful push toward the training value without a large rise in the perpendicular (sliding) component, it addresses the force deficit. If no output-gain edit moves the push much because the key joints are saturated, I will need a fix that targets the phase misread.

```python
dl = []
for e in [e for e in range(100) if S_tr[e]]:
    ta=first(O_tr[e,:,13]>0.2); tb=first(O_tr[e,:,13]>1.0)
    dl.append((O_tr[e,tb,3:6]-O_tr[e,ta,3:6])/(O_tr[e,tb,13]-O_tr[e,ta,13]))
tl_dir = np.mean(dl,0); tl_dir = tl_dir/np.linalg.norm(tl_dir)
print('lever tangent dir', np.round(tl_dir,3))
Jp = JK['turn'][0:3]
def push_stats(Wd, S, kp, label):
    a = np.clip(raw_act(Wd, S), -1, 1)[:, :7]
    acc = (kp*0.05*a) @ Jp.T
    along = acc @ tl_dir; perp = np.linalg.norm(acc - along[:,None]*tl_dir[None], axis=1)
    contrib = (kp*0.05*a) * (Jp.T @ tl_dir)[None]
    print(f'{label:28s} push along lever {along.mean():.3f}  perp {perp.mean():.3f}  per-joint {np.round(contrib.mean(0),3)}')
    return along.mean()
print('J^T t (push per unit joint accel):', np.round(Jp.T@tl_dir,3))
p_tr = push_stats(Wo, pre_tr, 45, 'train, orig policy, kp45')
p_tg = push_stats(Wo, pre_tg, 25, 'target, orig, kp25')
for name in ['k=sqrt2+vel.5', 'k=2(j0-3,5)+vel.5', 'k=2+vel.5', 'vel.5']:
    push_stats(CANDS[name], pre_tg, 25, 'target, '+name)
```