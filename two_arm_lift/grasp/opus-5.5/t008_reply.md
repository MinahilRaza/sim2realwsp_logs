HYPOTHESIS: robot0's gripper is slower in the target, and possibly differently loaded. Its grip on handle0 settles into a different configuration (finger gap about 0.021-0.022 against about 0.023-0.024 in training, d0 about 6 cm against about 5 cm). Grasp contact is lost, and later the policy reads its observations as a failed grasp and reopens both grippers.

In matched seed 56, robot0's fingers start closing at the same time in both environments. In the target they close more slowly, about 10 steps later. While holding, the target gap drifts down from 0.0229 to 0.0212, while in training it drifts up from 0.0226 to 0.024. Contact detection (gr0) is lost in the target, and finally both grippers are commanded open at step 290. Before I build on the "weaker gripper" idea, I want to pin down the physical change. I will compare, across all episodes, robot0's and robot1's finger gaps during grasps and when fully closed on nothing, and fit the free-air finger speed. Halved force should mean slower motion and less squeeze, so a larger gap. Halved speed through higher damping should mean the same squeeze. A smaller gap would point to something else, such as the handle sliding in the grip.

```python
def stats_gap(d, idx, robot):
    gsl = (65,66) if robot==0 else (115,116)
    gi = 2 if robot==0 else 3
    gaps=[]; gaps_closed_air=[]
    for e in idx:
        o=d['obs'][e]; ph=d['phases'][e]; a=d['actions'][e]
        g = o[:,gsl[0]]-o[:,gsl[1]]
        # obs at t is before action t; phases at t after action; use g[t+1] vs phase[t]
        gr = ph[:-1,gi]
        gaps.append(g[1:][gr])
    gaps=np.concatenate(gaps)
    return np.percentile(gaps,[5,25,50,75,95]) if len(gaps) else None
print('robot0 gap while grasp: train', stats_gap(tr, range(100),0), ' target', stats_gap(tg, range(20),0))
print('robot1 gap while grasp: train', stats_gap(tr, range(100),1), ' target', stats_gap(tg, range(20),1))
# global min gap per episode
for nm,d in [('train',tr),('target',tg)]:
    g0=d['obs'][:,:,65]-d['obs'][:,:,66]; g1=d['obs'][:,:,115]-d['obs'][:,:,116]
    print(nm, 'min gap0 pct', np.percentile(g0.min(1),[0,10,50,90]), 'min gap1', np.percentile(g1.min(1),[0,10,50,90]))
# free-air speed: max abs finger velocity per episode
for nm,d in [('train',tr),('target',tg)]:
    v0=np.abs(d['obs'][:,:,67]); v1=np.abs(d['obs'][:,:,117])
    print(nm, 'max |v finger0| pct', np.percentile(v0.max(1),[10,50,90]), ' robot1', np.percentile(v1.max(1),[10,50,90]))
```