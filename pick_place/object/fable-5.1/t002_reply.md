HYPOTHESIS: unknown (the target failures stall before or at grasp/lift, and "reach" happens far more often than in training, suggesting the hand ends up closer to the carton centre than intended — possibly the carton is shorter/lower or the gripper misses the grasp)

The forward pass reproduces the recorded actions exactly, so I can trust counterfactual forward passes. In the target, 18/20 episodes hit "reach" (grip site within 5 cm of carton centre) versus 37% in training, and the training-matched successes happen ~30 steps later; failures never grasp or never lift. Now I will compare the matched episodes (same seeds) step by step: the first step at which observations diverge, and which fields (milk_pos, milk_quat, joint_pos, eef_pos, gripper_qpos) differ, in order to see whether the environment difference is in the object (position/height/size), the robot dynamics, or the observations.

```python
seeds = tg['seed']
def first_div(a, b, tol=1e-6):
    d = np.abs(a-b).max(axis=-1)
    idx = np.where(d > tol)[0]
    return idx[0] if len(idx) else -1
for i, s in enumerate(seeds):
    o_tr = tr['obs'][s]; o_tg = tg['obs'][i]
    a_tr = tr['actions'][s]; a_tg = tg['actions'][i]
    fd = first_div(o_tr, o_tg)
    fda = first_div(a_tr, a_tg)
    # which fields differ at first divergence step
    diff = np.abs(o_tr[fd]-o_tg[fd])
    fields = [k for k,sl in OBS_FIELDS.items() if diff[sl].max() > 1e-6]
    print(f'seed {s:2d} tr_succ={tr["success"][s]} tg_succ={tg["success"][i]} first obs div step {fd}, first act div {fda}, fields: {fields}')
# look at step 0 observations: milk pos, joint pos etc
i=0; s=0
print('step0 train:', tr['obs'][s,0])
print('step0 target:', tg['obs'][i,0])
```