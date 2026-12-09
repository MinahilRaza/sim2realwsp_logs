HYPOTHESIS: the policy drives a 4.6 Hz limit cycle on the real robot; since velocity sensing matches training, the destabilizing difference is probably in other observation channels (body velocity/gravity/height, gripper angle) or in the plant's dead time, which I must pin down by comparing observation statistics and the plant response between environments

Velocity sensing is not the culprit: the reported joint velocities match the finite difference of positions with zero lag and gain ~0.9 in both environments. The remaining candidates are (i) observation channels whose distribution differs on the real robot (base velocities, gravity, body pose, gripper angle, obs noise) and (ii) the actuator's dead time. I now compare the mean and std of each observation group between the target rollouts and the training rollouts, overall and in the near-goal phase, and look at how the body-velocity terms contribute to tip_vel. Confirmation of (i): a channel with a clearly shifted or much noisier distribution on the robot (e.g. base_lin_vel noise feeding tip_vel, or f1x offset); if everything matches, the dead time of the actuator becomes the main suspect.

```python
groups = {'base_lin_vel':slice(0,3),'base_ang_vel':slice(3,6),'proj_grav':slice(6,9),'body_pose':slice(9,12),
          'arm_q_rel':OBS_FIELDS['hist5_arm_q_rel'],'arm_qd':OBS_FIELDS['hist5_arm_qd'],'target_b':OBS_FIELDS['hist5_target_b'],
          'err5':OBS_FIELDS['hist5_err5'],'tip_vel':OBS_FIELDS['hist5_tip_vel']}
def stack_obs(data):
    out=[]
    for e in range(len(data['length'])):
        L=data['length'][e]; out.append(data['obs'][e,:L])
    return np.concatenate(out)
TG = stack_obs(tg); TR = stack_obs(tr)
print(f"{'group':12s} {'target mean':40s} {'train mean':40s}")
for g,s in groups.items():
    print(f"{g:12s} tgt mean {np.round(TG[:,s].mean(0),3)} std {np.round(TG[:,s].std(0),3)}")
    print(f"{'':12s} trn mean {np.round(TR[:,s].mean(0),3)} std {np.round(TR[:,s].std(0),3)}")
# high-frequency noise estimate: std of first difference
print("\nstd of first difference (step-to-step), target vs train:")
for g,s in [('base_lin_vel',slice(0,3)),('base_ang_vel',slice(3,6)),('proj_grav',slice(6,9)),('body_pose',slice(9,12)),('arm_qd',OBS_FIELDS['hist5_arm_qd']),('tip_vel',OBS_FIELDS['hist5_tip_vel']),('arm_q_rel',OBS_FIELDS['hist5_arm_q_rel'])]:
    dT = np.concatenate([np.diff(tg['obs'][e,:tg['length'][e],s],axis=0) for e in range(20)])
    dR = np.concatenate([np.diff(tr['obs'][e,:tr['length'][e],s],axis=0) for e in range(100)])
    print(f"{g:12s} tgt {np.round(dT.std(0),3)}  trn {np.round(dR.std(0),3)}")
```