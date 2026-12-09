HYPOTHESIS: The 10 Hz command sending plus SDK dead time and trajectory following add enough phase lag around 4 Hz to push the policy's high-gain correction loop, which already rings slightly at about 5 Hz in training, into a sustained limit cycle.

The target rollouts show a clear 4.2 Hz cycle in el0, el1 and wr0 and in the filtered action target (wr1 target rms 0.27 rad against 0.04 in training), while the training arm is nearly still apart from a small ripple near 5 Hz. Four hertz is only about 2 command sends per period, so the send hold and dead time are a large phase lag there. Next I will compare every observation field late in the rollouts between both environments, to rule out a second difference (body motion, height, gravity, velocity scaling or noise) before attributing the failure to the command path alone. A large mean shift in a field would argue for a second cause.

```python
def late_obs(D, idx, k=100):
    out=[]
    for i in idx:
        n=D['length'][i]
        out.append(D['obs'][i,n-k:n])
    return np.concatenate(out)
for gid in range(4):
    A = late_obs(tr,[i for i in range(100) if tr['goal_id'][i]==gid])
    B = late_obs(tg,[i for i in range(20) if tg['goal_id'][i]==gid])
    print('--- goal', gid)
    for name in ['base_lin_vel','base_ang_vel','projected_gravity','body_pose','hist5_arm_q_rel','hist5_arm_qd','hist5_target_b','hist5_err5','hist5_tip_vel','act_hist9']:
        s = OBS_FIELDS[name]
        print(f"{name:18s} tr mean {np.round(A[:,s].mean(0),3)} std {np.round(A[:,s].std(0),3)}\n{'':18s} tg mean {np.round(B[:,s].mean(0),3)} std {np.round(B[:,s].std(0),3)}")
```