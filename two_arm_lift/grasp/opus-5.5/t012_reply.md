HYPOTHESIS: the policy's arm sequence is timed for an 8-step gripper close, and robot0's target gripper needs about 16 steps. The arms lift or move away before robot0 has a secure grasp, and the policy sometimes reads robot0's half-closed state as a failed grasp and reopens it.

The kinematic fit works (R² 0.92-0.98). Joints move only about 3-8% of the commanded 0.05·a per step, because the impedance gain is low, so each action acts more like a torque or velocity command. To measure "lift drive" straight from actions, I will regress the next-step change in each grip site's z (and xyz) on that robot's 7 arm actions. Then I can express counterfactual action changes as predicted vertical motion. With that map I will run the first causal test: on training states around grasp onset, replace robot0's gripper observation (qpos 65-66, qvel 67-68) with values typical of a still-closing gripper and see whether the predicted lift and the a[7] command change. If the policy's lift depends on robot0's gap, the counterfactual "still open" should reduce the lift. If it does not, the lift is timed on other cues (robot1 or arm state), which would explain why the slow robot0 gripper gets left behind.

```python
def act_to_eef(d, nE, robot):
    ep = OBS_FIELDS['robot%d_eef_pos'%robot]; ar = slice(0,7) if robot==0 else slice(8,15)
    X=[];Y=[]
    for e in range(nE):
        o=d['obs'][e]; a=d['actions'][e]
        for t in range(30,300):
            X.append(np.r_[a[t,ar],o[t,OBS_FIELDS['robot%d_joint_vel'%robot]],1]); Y.append(o[t+1,ep]-o[t,ep])
    X=np.array(X);Y=np.array(Y)
    B,_,_,_=np.linalg.lstsq(X,Y,rcond=None)
    pred=X@B; r2 = 1-((Y-pred)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)
    return B[:7].T, r2
A0,ra0 = act_to_eef(tr,100,0); A1,ra1=act_to_eef(tr,100,1)
print('R2', ra0, ra1)
print('robot0 action->d eef (per step, m)\n', A0.round(5)); print('robot1\n', A1.round(5))
```