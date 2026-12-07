HYPOTHESIS: A constant 2-step (100 ms) action delay in the target environment destabilises the policy's high-gain, almost bang-bang feedback loops. The joints and gripper go into limit cycles with a period of about 8 steps, so the hand cannot settle precisely on the carton, and grasps are late, missed, or lost during lift.

The action statistics fit this. In training the policy chatters, flipping sign almost every step late in the episode (flip rate about 0.95), with near-saturated joint actions (mean |a| 0.8-0.97). A chatter like that averages out when there is no delay. In the target the flip rate falls to about 0.25 per step, an oscillation with a period of about 8 steps, which is what a relay controller produces with a 2-step dead time. The gripper command a[7] likewise cycles between -1 and +0.4 every ~8 steps during the approach, and the fingers bounce between 25 and 38 mm instead of opening cleanly. Before choosing between the two classes of fix (lowering the loop gain, or making the policy read a predicted state), I need to know how saturated the pre-clip outputs are and how large the policy's local feedback gains are. So I'll compute the pre-clip output distribution per action dimension, and finite-difference Jacobians of the actions with respect to the main state inputs, on recorded training observations.

```python
W = {n: load_original(n) for n in NAMES}
def fwd(W, obs):
    return policy_forward(W, obs.reshape(-1,64))
x, pre0, h0, pre1, h1, out = fwd(W, obs_tr[:20])
out = np.asarray(out)
# check policy reproduces recorded actions
pa = np.clip(out,-1,1).reshape(20,500,8)
print('max |policy - recorded| train', np.abs(pa-act_tr[:20]).max())
xg, *_ , outg = fwd(W, obs_tg); print('max |policy - recorded| target', np.abs(np.clip(np.asarray(outg),-1,1).reshape(20,500,8)-act_tg).max())
print('pre-clip |out| quantiles per dim (50,75,90)\n', np.percentile(np.abs(out),[50,75,90],axis=0).round(2))
print('frac saturated (|out|>1)', (np.abs(out)>1).mean(0).round(2))
print('NORM keys', list(NORM.keys()) if isinstance(NORM, dict) else type(NORM))
```