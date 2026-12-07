HYPOTHESIS: the target's pot-position sensor fault (+9.8 mm x bias and about 3 mm white noise on all pot and handle position fields) perturbs the reach trajectory by only 5 to 15 mm. That is enough to push robot0 into a fragile mode the policy already has, in which it hovers near handle0 with the gripper open and never grasps. The sensor fault does not create a new failure; it makes an existing weak spot of the policy fire more often.

Before contact the arm trajectories diverge only gradually (robot0's eef differs by 5 to 13 mm at steps 20 to 25), and that range is the same for target successes and failures. The outcome is therefore sensitive to small approach perturbations near the grasp decision. To check the "existing weak spot" idea, I will characterise all 100 training rollouts: how many fail, and how (robot0 never grasps, robot1 never grasps, one-sided lift, drop). I will also estimate the target success rate from the selection pattern: all 10 successes come from seeds 0 to 13, and the failures come from 0 to 13 plus seeds up to 43. If robot0's no-grasp hover also appears in some training failures, the fix should both remove the bias and make robot0's closing decision more robust.

```python
s_all = summary(tr, range(100))
s_all['g0first']=tr['phase_first_step'][:,2]; s_all['g1first']=tr['phase_first_step'][:,3]
print('train failures:'); print(s_all[~s_all.succ].to_string())
print('train success rate', s_all.succ.mean(), ' seeds 0-43 train success', s_all.succ[:44].mean(), 'failures in 0-43:', list(np.where(~s_all.succ[:44])[0]))
print('train eps with g0frac<0.05:', list(np.where(s_all.g0frac<0.05)[0]), ' g1frac<0.05:', list(np.where(s_all.g1frac<0.05)[0]))
```