HYPOTHESIS: A constant 2-step action delay in the target environment makes the policy act on a state that is 100 ms stale. Its fast reaching and gripper feedback then overshoots near the carton, toppling the carton before the grasp in 35% of target episodes (7% in training), and destabilises the hold during lift and carry, causing drops.

Toppling before the first grasp is the dominant failure. It happens in 7/20 target episodes (2, 10, 16 fail outright, 1 and 18 struggle) against 7/100 in training, and in training such episodes succeed only 14% of the time. Further failures are drops after lift (9, 13), and episodes 5 and 19 also fail in training. The principled fix is to make the policy act on the state its action will meet: the action chosen at t takes effect at t+2, so ideally a[t] = π(obs[t+2]). Before building a predictor into the first layer, I need to know which input groups carry the difference between π(obs[t]) and π(obs[t+2]). I'll swap one input group at a time from obs[t+2] into obs[t] and measure what fraction of the action change that swap reproduces. A large share from joint_pos/cos/sin and eef_pos means extrapolating joint motion is the key. If milk_to_eef or the gripper groups dominate, the predictor must cover those too.

```python
groups = list(OBS_FIELDS.keys())
def group_attrib(obs, k=2, T0=10, T1=480):
    o0 = obs[:, T0:T1].reshape(-1,64); o2 = obs[:, T0+k:T1+k].reshape(-1,64)
    a0 = np.asarray(policy_forward(W, o0)[-1]); a2 = np.asarray(policy_forward(W, o2)[-1])
    a0c, a2c = np.clip(a0,-1,1), np.clip(a2,-1,1)
    tot = np.abs(a2c - a0c).mean(0)
    res = {}
    for g in groups:
        sl = OBS_FIELDS[g]; o = o0.copy(); o[:, sl] = o2[:, sl]
        ag = np.clip(np.asarray(policy_forward(W, o)[-1]),-1,1)
        # fraction of the change explained: 1 - |a2 - ag| / |a2 - a0|
        res[g] = 1 - np.abs(a2c - ag).mean(0) / tot
    return tot, res
tot, res = group_attrib(obs_tg)
print('target mean |pi(o[t+2]) - pi(o[t])| per action dim', tot.round(3))
for g in groups: print(f'{g:18s}', res[g].round(2))
tot2, res2 = group_attrib(obs_tr[:40])
print('train mean |pi(o[t+2]) - pi(o[t])|', tot2.round(3))
for g in groups: print(f'{g:18s}', res2[g].round(2))
```