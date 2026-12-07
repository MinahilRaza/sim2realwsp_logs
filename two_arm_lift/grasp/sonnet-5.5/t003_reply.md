HYPOTHESIS: The target environment makes grasping or holding the pot harder (e.g. heavier pot, weaker grip or lower friction), so grasps come late and lifted pots are dropped.

Target failures fall into two groups. In 6 of 10 (seeds 11, 56, 68, 72, 73, 79) the pot reaches success height and is later lost. In the rest (14, 28, 53, 65) it is never lifted, and grasp0 starts much later than in training (65: 129 vs 50; 11: 108 vs 34; 72: 99 vs 33). The successful target episodes look almost identical to training, apart from seed 5 grasping late (160 vs 110). Matched episodes start from the same state, so the first step where target and training observations diverge shows when the dynamics first differ. Free arm motion in the first steps, before any contact, would mean an actuator or gravity change; first divergence at contact would mean an object or grip change. I will also plot pot height, gripper finger positions and gripper actions over time for the failures.

```python
def first_div(a, b, tol):
    d = np.abs(a-b).max(-1)
    idx = np.where(d>tol)[0]
    return idx[0] if len(idx) else -1
for i,s in enumerate(seeds):
    o_t, o_r = tg['obs'][i], tr['obs'][s]
    a_t, a_r = tg['actions'][i], tr['actions'][s]
    print(s, 'obs0 diff', np.abs(o_t[0]-o_r[0]).max().round(5),
          'div obs>1e-4', first_div(o_t,o_r,1e-4), '>1e-3', first_div(o_t,o_r,1e-3), '>1e-2', first_div(o_t,o_r,1e-2),
          'act div>1e-3', first_div(a_t,a_r,1e-3))
```