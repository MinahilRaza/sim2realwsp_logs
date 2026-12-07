HYPOTHESIS: the target adds a constant +1 cm bias in x and about 3 mm of white noise per axis to the cube_pos and gripper_to_cube_pos observations. The bias gives the policy a persistent wrong action (joints 3, 5, 6 and the gripper), and the noise adds large jitter on joint 2 (rms 0.23–0.27).

The counterfactuals on training observations separate the two effects. The bias produces systematic mean shifts that never average out: joint 3 about +0.08 in the hold phase (0.004 rad per step), joint 5 +0.066, joint 6 +0.075, joint 2 −0.03, gripper −0.06. In hold this pushes the held cube out of its normal grasp position. The noise has zero mean shift but adds large random jitter, mostly on joint 2 (rms 0.25 against a baseline rms of 0.74). The bias is the clear cause to fix first. The correction is to shift the policy's reading of its two x-inputs back by 1 cm through b0, since the network treats the target's inputs as raw sensor values. I'll look at NORM, then build the correction from the original W0 and b0 and check it offline, before saving.

```python
print(type(NORM), (list(NORM.keys()) if isinstance(NORM, dict) else None))
mean = np.asarray(NORM['obs_mean']) if isinstance(NORM, dict) else None
var = np.asarray(NORM['obs_var']); eps = float(np.asarray(NORM['epsilon'])); clipv = float(np.asarray(NORM['clip_obs']))
sd = np.sqrt(var+eps)
print('clip_obs', clipv, 'eps', eps)
print('sd for cube_pos x,y,z:', sd[0:3].round(4), ' g2c x,y,z:', sd[7:10].round(4))
print('mean for cube_pos:', mean[0:3].round(4), ' g2c:', mean[7:10].round(4))
W0o = load_original('W0'); b0o = load_original('b0')
print('W0 col norms (cube xyz):', np.linalg.norm(W0o[:,0:3],axis=0).round(2), ' g2c xyz:', np.linalg.norm(W0o[:,7:10],axis=0).round(2))
# bias correction: policy should read (obs - delta); x_i' = x_i - delta/sd_i  =>  b0' = b0 - W0[:,i]*delta/sd_i  for i in {0,7}
DELTA = 0.010
b0_new = b0o - W0o[:,0]*DELTA/sd[0] - W0o[:,7]*DELTA/sd[7]
Wb = {k: load_original(k) for k in NAMES}
Wb['b0'] = b0_new
# offline check 1: edited policy on bias-shifted train obs == original policy on clean train obs (up to clipping)
O_shift = perturb(O_tr, DELTA, 0.0)
a_edit = policy_act(Wb, O_shift.reshape(-1,60)).reshape(100,500,8)
print('check1 max |a_edit(shifted) - a_ref(clean)|:', np.abs(a_edit-a_ref).max())
# offline check 2: on real target obs, early steps, edited vs original vs matched train action
for nm, Wx in [('original',{k: load_original(k) for k in NAMES}),('bias-fixed',Wb)]:
    aT = policy_act(Wx, O_tg.reshape(-1,60)).reshape(20,500,8)
    for pn,sl in [('t<5',slice(0,5)),('t<30',slice(0,30))]:
        d = (aT - A_tr[:20])[:,sl]
        print(f'{nm:11s} {pn}: mean shift vs train action', d.mean((0,1)).round(3), ' rms', np.sqrt((d**2).mean((0,1))).round(3))
```