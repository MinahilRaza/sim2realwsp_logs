HYPOTHESIS: The 2-step action delay makes the derivative inputs (joint_acc, joint_vel, gripper_qvel), which in training let the policy read its own last action, reflect the action from 3 steps ago. The policy's fast self-feedback (a period-2 dither in training) therefore becomes a period-6 limit cycle that swings the arm and gripper commands and spoils the approach and grasp.

The averaged Jacobians are mixed in sign and strongly cross-coupled between joints. Averaged over saturated and unsaturated states, they don't show directly which pathway drives the dither. So I'll localise causally instead. On late training states where the arm is still and the policy dithers at period 2, I'll set each derivative input group to its training mean (normalised value 0) and see whether the alternation disappears and the action collapses to its local average. I'll also measure how well the counterfactual action matches the 5-step moving average of the recorded actions, over all training steps 20-480. If neutralising joint_acc (or another group) removes the alternation and the result tracks the moving-average action closely, that group is the self-feedback pathway and attenuating it is a candidate fix. If the alternation persists, the dither comes from elsewhere.

```python
from scipy.ndimage import uniform_filter1d
def cf_actions(obs, groups_zero, scale=0.0, Wd=None):
    Wd = Wd or W
    o = obs.reshape(-1,64); x = normalize(o).copy()
    for g in groups_zero:
        sl = OBS_FIELDS[g]; x[:, sl] *= scale
    return np.clip(fwd_x(Wd, x), -1, 1).reshape(obs.shape[0], obs.shape[1], 8)
# late dithering window in training
late = obs_tr[:20, 300:340]; alate = act_tr[:20, 300:340]
def alt_score(a):  # mean lag-1 autocorrelation over joints 0-6 and |a|
    d = a - a.mean(1, keepdims=True)
    return ((d[:,1:]*d[:,:-1]).sum((0,1))/(d*d).sum((0,1))+1e-9).round(2), np.abs(a).mean((0,1)).round(2)
print('recorded late: acf1, |a|', alt_score(alate))
combos = [['joint_acc'], ['joint_vel'], ['gripper_qvel'], ['joint_acc','joint_vel'], ['joint_acc','joint_vel','gripper_qvel']]
for c in combos:
    a = cf_actions(late, c); print('zero', c, alt_score(a))
# match to moving average of recorded actions over whole training episodes
ma = uniform_filter1d(act_tr[:20], 5, axis=1)
base = act_tr[:20]
print('baseline |a - MA5| (steps 20-480)', np.abs(base - ma)[:,20:480].mean((0,1)).round(3))
for c in combos:
    a = cf_actions(obs_tr[:20], c)
    print('zero', c, '|a_cf - MA5|', np.abs(a - ma)[:,20:480].mean((0,1)).round(3))
```