In the target the handle holds about 0.9 rad while the grip site drifts away from it (d grows from 0.04 to 0.06 m and the fingers close). Then the handle snaps back at about 0.01 rad/step, and faster below 0.5 rad. So the target handle has a restoring spring and the policy's push does not hold it open. In the training failure (episode 11) the handle stays put once released. During the push the target actions have |a|≈0.3 against 0.55 in training at the same phase. My next step is a counterfactual forward-pass test of why the actions are weaker: in the target pushing window (t=100-160), I replace each input group (joint velocity and acceleration, handle and door fields, gripper, arm pose) with training values and see which group restores the action magnitude.

```python
x_mean = NORM['obs_mean']; 
W = current_weights()
def act(obs): return policy_forward(W, obs)[-1]
win = slice(100,160)
succ_tr = [e for e in range(100) if tr['success'][e]]
Ot = O_tg[:, win].reshape(-1,64); Otr = O_tr[succ_tr][:, win].reshape(-1,64)
a_t = act(Ot); a_tr = act(Otr)
print('mean act target   ', a_t.mean(0).round(2))
print('mean act train    ', a_tr.mean(0).round(2))
groups = {'joint_vel':'joint_vel','joint_acc':'joint_acc','gripper':['gripper_qpos','gripper_qvel'],
          'handle_qpos':'handle_qpos','hinge':'hinge_qpos','h2e':'handle_to_eef_pos','eef_pos':'eef_pos',
          'joint_pos':['joint_pos','joint_pos_cos','joint_pos_sin'],'eef_quat':['eef_quat','eef_quat_site'],
          'door_hdl_pos':['door_pos','handle_pos','door_to_eef_pos']}
rng = np.random.RandomState(0)
for g,fl in groups.items():
    fl = [fl] if isinstance(fl,str) else fl
    Oc = Ot.copy()
    for fn in fl:
        s = f[fn]
        # replace by train window mean of the group (train success mean at the same window)
        Oc[:, s] = Otr[:, s].mean(0)
    ac = act(Oc)
    print('%-13s replaced by train mean -> |a|arm %.3f  mean joints:'%(g, np.abs(ac[:,:7]).mean()), ac.mean(0).round(2))
print('orig target |a|arm %.3f ; train |a|arm %.3f'%(np.abs(a_t[:,:7]).mean(), np.abs(a_tr[:,:7]).mean()))
# velocity scaling counterfactual
for sc in [0.5,1,2,4]:
    Oc = Ot.copy(); 
    Oc[:, f['joint_vel']] *= sc; Oc[:, f['joint_acc']] *= sc
    print('vel/acc x',sc,'|a|arm %.3f'%np.abs(act(Oc)[:,:7]).mean(), act(Oc).mean(0).round(2))
```