HYPOTHESIS: The target gripper actuates ~3.3x slower (finger command integrator step 0.06 instead of 0.2), so the arm reverses into the lift before the fingers have reached the carton, and the late release carries the carton past its compartment; the gripper command must anticipate, or the arm reversal must wait for the fingers.

The 6-step swap attributes essentially the whole a1+a3 reversal to joint_vel (about -6.5 of a -5.6 drop), with gripper position and velocity contributing almost nothing over that window. That means the reversal is self-reinforcing through the arm's own velocity, so this coarse swap hides whatever starts it. In seed 0 the first sign of reversal is a3 collapsing one or two steps after the fingers begin to move, and it happens two steps later in the target, which hints that the onset of finger motion may be the seed of the reversal. I will therefore do a step-by-step attribution (swap each group with its value one step earlier) from just before the close command to the reversal, for a3 and a1, in a few matched episodes. If finger motion seeds the reversal, grip_qpos/grip_qvel should carry the first negative increments, before joint_vel takes over.

```python
def stepwise(d, seed, t0, t1, outs=(1, 3)):
    e = int(np.where(d['seed'] == seed)[0][0]); o = d['obs'][e]
    rows = []
    for t in range(t0, t1):
        b = pre_out(W, o[t:t+1])[0]; bprev = pre_out(W, o[t-1:t])[0]
        row = dict(t=t, a7=b[7], a1=b[1], a3=b[3], w=1000*(o[t, 60] - o[t, 61]), gv=1000*(o[t, 62] - o[t, 63]))
        for g, sl in groups.items():
            oc = o[t:t+1].copy(); oc[0, sl] = o[t-1, sl]
            p = pre_out(W, oc)[0]
            row[g[:9]] = sum(b[k] - p[k] for k in outs)
        rows.append(row)
    return pd.DataFrame(rows)
for seed, t0, t1 in [(0, 70, 81), (18, 76, 87)]:
    print(f'=== seed {seed} TRAIN: one-step contributions to a1+a3 ==='); print(stepwise(tr, seed, t0, t1).round(2).to_string(index=False))
    print(f'=== seed {seed} TARGET ==='); print(stepwise(tg, seed, t0, t1 + 2).round(2).to_string(index=False))
```