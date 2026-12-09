HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz, which causes the sustained oscillation.

The command-path logic is exact: replaying recorded actions reproduces the robot's reference and sent commands to about 1e-7 rad, and the training delay and joints to within a few mrad on average. The step-0 velocity differences come from the gripper joint velocity, which I zeroed. So the error is in how the closed loop is assembled. I will run both surrogates beside the record from the same start and print where actions and joints first diverge.

```python
o = simulate(W0orig,'tg',init_tg,T=120,noise=0.0,collect=True)
i=1
for k in [0,1,2,3,5,8,12,20,30,50,80,110]:
    print(k, 'q sim', np.round(o['Q'][k,i],3), 'rec', np.round(tlogs[i]['q'][k],3))
    print(k, 'a sim', np.round(o['A'][k,i,:6],3), 'rec', np.round(tg['actions'][i,k,:6],3))
    d = np.abs(o['O'][k,i]-tg['obs'][i,k])
    print('   obs diff max by field', {f: round(float(d[OBS_FIELDS[f]].max()),3) for f in ['base_lin_vel','base_ang_vel','projected_gravity','body_pose','hist5_arm_q_rel','hist5_arm_qd','hist5_target_b','hist5_err5','hist5_tip_vel','act_hist9']})
```