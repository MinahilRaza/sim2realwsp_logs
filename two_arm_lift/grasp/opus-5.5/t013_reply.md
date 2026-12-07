HYPOTHESIS: the policy's arm sequence is timed for an 8-step gripper close, and robot0's target gripper needs about 16. The arms lift or move away before robot0 has a secure grasp, and the half-closed robot0 gripper is sometimes read as a failed grasp and reopened.

The action-to-motion map is clear and fits well for z (R² 0.96 and 0.93). Vertical motion of robot0's grip site is mainly driven by shoulder joint a[1] (-0.00047 m per step per unit). For robot1 it is a[9], a[10] and a[11]. Before any counterfactuals I will check that policy_forward on the recorded observations reproduces the recorded actions in both datasets. Then I will run the first causal test. On training states from 5 steps before to 10 steps after grasp0 onset, I will replace robot0's finger observations with a "slow, still-closing" version (gap larger by +0.01, +0.02 and +0.03 m, velocity like the target). I will measure the change in predicted robot0 and robot1 lift drive and in a[7].

```python
W = {n: load_original(n) for n in NAMES}
for nm,d,nE in [('train',tr,100),('target',tg,20)]:
    o = d['obs'][:nE].reshape(-1,119); a = d['actions'][:nE].reshape(-1,16)
    pa = policy_act(W, o)
    print(nm, 'max abs diff policy vs recorded', np.abs(np.asarray(pa)-a).max())
print(NORM.keys() if hasattr(NORM,'keys') else NORM)
```