HYPOTHESIS: The target gripper has a much lower finger force limit (finger speed capped at 0.050 m/s); the policy starts opening the gripper only about 5-15 steps before the fingers reach the handle and opens it hesitantly, which the weak gripper cannot complete in time or against contact, so the handle does not enter the gripper; a looser hold during the pull is a secondary effect.

The local sensitivities show that a[7] during the approach reads the finger state strongly: a more closed finger 1 or a finger 1 moving in the closing direction pushes a[7] toward open, and a finger moving toward open pushes a[7] back toward close, which is the hesitant damping seen in the sign patterns. Among the geometric inputs, the x components of handle offset, door offset, handle position and eef position matter most, but no single input dominates, and small local perturbations may miss what actually triggers the switch from close to open. To find the trigger, I will do a swap experiment on recorded episodes: take a state shortly before the opening starts (a[7] positive) and a state shortly after (a[7] negative) from the same episode, transplant one observation group at a time from the later state into the earlier one, and measure how far a[7] moves toward its later value. The groups that carry most of the change are the pathway I would need to adjust to make the opening start earlier.

```python
def swap_attr(O, t_a, t_b, eps):
    rows = {g:[] for g in groups}; rows['ALL']=[]; rows['geom(all pos/joint)']=[]; rows['grip(qpos+qvel)']=[]; rows['vel+acc']=[]
    for e in eps:
        A_ = O[e,t_a].copy(); B_ = O[e,t_b].copy()
        a0 = a_out(W, A_[None])[0,7]; b0 = a_out(W, B_[None])[0,7]
        for g,sl in groups.items():
            X = A_.copy(); X[sl] = B_[sl]
            rows[g].append(a_out(W, X[None])[0,7]-a0)
        X = A_.copy()
        for g in ['door_to_eef','handle_to_eef','joint_pos','jcos','jsin','eef_pos','eef_quat','eef_quat_site']: X[groups[g]] = B_[groups[g]]
        rows['geom(all pos/joint)'].append(a_out(W, X[None])[0,7]-a0)
        X = A_.copy(); X[60:64] = B_[60:64]; rows['grip(qpos+qvel)'].append(a_out(W, X[None])[0,7]-a0)
        X = A_.copy(); X[35:49] = B_[35:49]; rows['vel+acc'].append(a_out(W, X[None])[0,7]-a0)
        rows['ALL'].append(b0-a0)
    return {k: (np.mean(v), np.std(v)) for k,v in rows.items()}
eps = list(range(100))
for (ta,tb) in [(22,30),(24,34),(20,28)]:
    r = swap_attr(To, ta, tb, eps)
    print(f'--- swap features of t={tb} into state t={ta} (train, 100 eps): mean change in a7 (std)')
    for k,(m,s) in r.items(): print(f'   {k:22s} {m:+.3f} ({s:.3f})')
```