HYPOTHESIS: The target gripper has a much lower finger force limit (finger speed capped at 0.050 m/s); the policy starts opening the gripper only about 5-15 steps before the fingers reach the handle and opens it hesitantly, which the weak gripper cannot complete in time or against contact, so the handle does not enter the gripper; a looser hold during the pull is a secondary effect.

The sign patterns of a[7] are very regular: the policy keeps the gripper closed during the reach, then from about t=27-33 opens with a hesitant pattern (roughly three open steps to one close step), which looks like the policy regulating opening speed through feedback from the finger state. Episodes where the handle is first pushed with finger 0 under 1 cm open succeed only 74% of the time in training (all six training failures are in this group) against 96-100% otherwise, so late opening is the existing weak point, and the target gripper makes it worse: finger 0 can then neither open in time nor force its way open. The remedy that follows from this is to make the policy start opening earlier and without hesitation, which should help in both environments. To do that by a justified weight edit I need to know which inputs drive a[7] during the approach. I will measure this with counterfactual forward passes: perturb each observation group (handle offset, door offset, eef position, joint angles, finger positions, finger velocities) on recorded approach states and record the change in a[7].

```python
W = {n: load_original(n) for n in NAMES}
sd = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
print('clip_obs', NORM['clip_obs'], ' obs sd for h2e', sd[10:13], ' door2eef', sd[7:10], ' eef', sd[49:52], ' gripper qpos', sd[60:62], ' qvel', sd[62:64])
def a_out(Wd, obs):
    return policy_forward(Wd, obs)[5]
# sanity: recorded actions reproduced
out = a_out(W, To[:5].reshape(-1,64)); print('max |clip(out)-recorded|', np.abs(np.clip(out,-1,1)-Ta[:5].reshape(-1,8)).max())

# approach states: train, t in [18,34]
S = To[:, 18:35].reshape(-1,64)
base = a_out(W, S)[:,7]
groups = {'door_pos':slice(0,3),'handle_pos':slice(3,6),'hinge':slice(6,7),'door_to_eef':slice(7,10),'handle_to_eef':slice(10,13),'handle_q':slice(13,14),
          'joint_pos':slice(14,21),'jcos':slice(21,28),'jsin':slice(28,35),'jvel':slice(35,42),'jacc':slice(42,49),'eef_pos':slice(49,52),
          'eef_quat':slice(52,56),'eef_quat_site':slice(56,60),'grip_qpos':slice(60,62),'grip_qvel':slice(62,64)}
# per-dimension finite difference: +0.5 normalised sd
res = []
for i in range(64):
    S2 = S.copy(); S2[:,i] += 0.5*sd[i]
    d = a_out(W, S2)[:,7]-base
    res.append(d.mean())
res = np.array(res)
fld = np.array(tr['obs_fields'])
print('mean change of a7 (pre-clip) for +0.5 sd on each input, approach states t=18..34:')
for g,sl in groups.items():
    print(f'  {g:14s}', res[sl].round(3))
print('base a7 mean', base.mean().round(3), ' std', base.std().round(3))
```