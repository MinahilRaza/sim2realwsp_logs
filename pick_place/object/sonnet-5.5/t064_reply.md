HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. The gate fixes the close height, but in some episodes the policy's own "stop descending, close and lift" decision fires above the gate threshold, which could cause a hover or retry loop.

The seed 15 trace shows this decision. At t = 68 the policy reversed from descending (−12.5 mm intended) to rising (+14.5 mm) and commanded a full close at s ≈ −0.6 cm, without any physical blocking (the hand was moving freely). With open fingers, the descent probe keeps intended dz near 0 or upward at all depths. So under the gate this episode could hover, or rise and retry.

Open-finger stalls are rare in the recorded data: 42 training states in 7 episodes (mostly failures) and 13 target states, and there the policy usually commands open (93%). Before deciding whether the gate needs an exit for this case, I need to know what triggers the policy's "lift now" decision. I will run a group-substitution attribution between the descending state at t = 66 and the lifting state at t = 68 in seed 15. I will swap each input group (joint velocity, joint acceleration, gripper position and velocity, relative position, joint and eef pose) into the t = 68 observation and see which group restores the downward intent and removes the close.

```python
groups_ = {'rel_pos':['milk_to_eef_pos'],'rel_quat':['milk_to_eef_quat'],'milk':['milk_pos','milk_quat'],
           'joint_pos':['joint_pos','joint_pos_cos','joint_pos_sin'],'joint_vel':['joint_vel'],'joint_acc':['joint_acc'],
           'eef':['eef_pos','eef_quat','eef_quat_site'],'grip_q':['gripper_qpos'],'grip_v':['gripper_qvel']}
def attrib(D, e, t_from, t_to, Wn=Worig):
    xa = D['obs'][e,t_to].copy(); xb = D['obs'][e,t_from]
    a0_ = np.clip(policy_forward(Wn, xa[None])[-1],-1,1); dz0 = dp_q(xa[None,O['joint_pos']], a0_)[0,2]*1e3
    a1_ = np.clip(policy_forward(Wn, xb[None])[-1],-1,1); dz1 = dp_q(xb[None,O['joint_pos']], a1_)[0,2]*1e3
    print(f'ep {e}: state t{t_to}: dz {dz0:+.1f} g {a0_[0,7]:+.2f} | state t{t_from}: dz {dz1:+.1f} g {a1_[0,7]:+.2f}')
    for gname, fl in groups_.items():
        x_ = xa.copy()
        for f_ in fl: x_[O[f_]] = xb[O[f_]]
        a_ = np.clip(policy_forward(Wn, x_[None])[-1],-1,1); dz_ = dp_q(x_[None,O['joint_pos']], a_)[0,2]*1e3
        print(f'   swap {gname:9s} from t{t_from}: dz {dz_:+6.1f}  g {a_[0,7]:+.2f}')
    print('   joint_vel t_to', np.round(xa[O['joint_vel']],3), '\n   joint_vel t_from', np.round(xb[O['joint_vel']],3))
    print('   grip q/v t_to', np.round(xa[O['gripper_qpos']],4), np.round(xa[O['gripper_qvel']],4), ' t_from', np.round(xb[O['gripper_qpos']],4), np.round(xb[O['gripper_qvel']],4))
attrib(tg, 13, 66, 68)
attrib(tg, 13, 64, 67)
```