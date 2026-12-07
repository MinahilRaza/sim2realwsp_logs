HYPOTHESIS: The target handle has a stronger return spring or resistance, so the policy's weak velocity-driven push cannot hold the handle past about 1 rad and it snaps back before the door opens.

Run 9 showed that in the target the handle stalls at about 0.9 rad while the grip site drifts away from it, and the handle then snaps back at about 0.01 rad/step. The training handle does not return when released. The target arm commands during the push are also smaller (|a|≈0.3 against 0.55). Now I'll test which input group makes the target actions weaker. I replace each group (joint velocity and acceleration, gripper, handle, door, arm pose) with the training-window mean in a counterfactual forward pass on the target observations. I also scale the velocity and acceleration inputs to see whether the policy is velocity-driven. If one group restores the training action magnitude, that is the pathway to edit.

```python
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
for g,fl in groups.items():
    fl = [fl] if isinstance(fl,str) else fl
    Oc = Ot.copy()
    for fn in fl:
        s = f[fn]
        Oc[:, s] = Otr[:, s].mean(0)
    ac = act(Oc)
    print('%-13s replaced by train mean -> |a|arm %.3f  mean joints:'%(g, np.abs(ac[:,:7]).mean()), ac.mean(0).round(2))
print('orig target |a|arm %.3f ; train |a|arm %.3f'%(np.abs(a_t[:,:7]).mean(), np.abs(a_tr[:,:7]).mean()))
for sc in [0.5,1,2,4]:
    Oc = Ot.copy()
    Oc[:, f['joint_vel']] *= sc; Oc[:, f['joint_acc']] *= sc
    print('vel/acc x',sc,'|a|arm %.3f'%np.abs(act(Oc)[:,:7]).mean(), act(Oc).mean(0).round(2))
```