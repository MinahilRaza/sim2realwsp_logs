HYPOTHESIS: The arm in the target environment responds more weakly or more slowly to the same joint commands (reduced actuation gain, action scaling, delay, or extra joint damping), so it moves slower in free space from step 5 on and lacks the force to finish turning the handle and pull the door.

The traces show the divergence starts at t=5, in free space, long before any contact: with identical initial states and saturated actions the target arm is 4-5 cm further from the handle at t=20, and the handle starts turning about 30 steps later. So the change is not in the door alone; the arm itself moves less per commanded action. The failures then stall with all actions saturated at 1.0, handle at about 1.09 rad and hinge at about 0.044 rad, which looks like a force limit. The gripper command also becomes jittery in target. Next I will quantify the arm's response in the first steps: per-joint position change per step against the action in both environments, to distinguish a gain reduction, a delay, or a per-joint difference. If the ratio of joint motion per unit action is a constant below 1 across joints, it is a global gain change; if only some joints differ, it is joint-specific.

```python
ep = 2
print('actions train t=0..11'); print(tr['actions'][ep, :12, :7])
print('actions target t=0..11'); print(tg['actions'][ep, :12, :7])
print('joint pos delta from t=0, train'); print((tr['obs'][ep, :12, 14:21] - tr['obs'][ep, 0, 14:21]))
print('joint pos delta from t=0, target'); print((tg['obs'][ep, :12, 14:21] - tg['obs'][ep, 0, 14:21]))
print('joint vel train'); print(tr['obs'][ep, :12, 35:42])
print('joint vel target'); print(tg['obs'][ep, :12, 35:42])

# per-joint: regress dq(t->t+1) on action over free-space steps (before handle contact, t<25) for all 20 matched episodes
def dq_stats(D, n_ep, T=25):
    q = D['obs'][:n_ep, :T+1, 14:21]; a = D['actions'][:n_ep, :T, :7]
    dq = q[:, 1:] - q[:, :-1]
    res = []
    for j in range(7):
        x = a[:, :, j].ravel(); y = dq[:, :, j].ravel()
        slope = (x * y).sum() / (x * x).sum()
        res.append(slope)
    return np.array(res)
s_tr = dq_stats(tr, 20); s_tg = dq_stats(tg, 20)
print('dq per unit action (train) ', s_tr)
print('dq per unit action (target)', s_tg)
print('ratio target/train         ', s_tg / s_tr)
```