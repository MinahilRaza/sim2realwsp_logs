HYPOTHESIS: the policy's arm sequence is timed for a gripper that closes in about 8 steps. In the target, robot0's fingers need about 16. The arms start lifting (or the grip site moves away) before robot0 has a secure grasp, and at other times the policy reads the half-closed robot0 gripper as a failed grasp and reopens it (seed 53), giving missed grasps (53, 65), off-centre grasps that tilt or slip (73, 79) and later drops (56, 72).

The windows support this. In seed 65 the pot lifts from about step 52, while robot0's gap is still 0.045 and d0 is growing (0.018 → 0.11), so robot0 closes on air. In seed 53 the policy commands robot0 open at step 32, when the gap is 0.056; in training it had already closed by then. In seeds 73 and 79 the lift starts while robot0 is still closing, and the grasp settles 5-8 mm further from the handle centre (d0 0.017-0.024 against 0.009-0.017). Next I will check how the network reads its gripper state. With counterfactual forward passes on training states around grasp and lift onset, I will replace robot0's (or robot1's) finger qpos/qvel with "still open / closing" values and measure the change in arm actions. To express the effect on lifting, I need a map from joint actions to grip-site vertical velocity, so I will first fit a local linear (Jacobian-like) model from recorded data. This is a model of the robot, not of the policy weights.

```python
# Local linear map: delta eef pos (next step) vs delta joint pos, per robot, from training data in lift-ish phases
def jac_fit(d, nE, robot):
    jq = OBS_FIELDS['robot%d_joint_pos'%robot]; ep = OBS_FIELDS['robot%d_eef_pos'%robot]
    X=[];Y=[]
    for e in range(nE):
        o=d['obs'][e]
        ph=d['phases'][e]
        for t in range(30,200):
            X.append(o[t+1,jq]-o[t,jq]); Y.append(o[t+1,ep]-o[t,ep])
    X=np.array(X);Y=np.array(Y)
    Jt,res,_,_=np.linalg.lstsq(X,Y,rcond=None)
    pred=X@Jt
    r2 = 1-((Y-pred)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)
    return Jt.T, r2
J0,r20 = jac_fit(tr,100,0); J1,r21 = jac_fit(tr,100,1)
print('R2 robot0', r20, 'robot1', r21)
print(J0.round(3)); print(J1.round(3))
# how does the commanded delta (0.05*a) relate to actual delta joint pos?
jq0=OBS_FIELDS['robot0_joint_pos']
dq = tr['obs'][:,1:,jq0]-tr['obs'][:,:-1,jq0]; cmd = 0.05*tr['actions'][:,:-1,0:7]
print('ratio actual/commanded joint delta (regression slope per joint):', [(np.sum(dq[...,j]*cmd[...,j])/np.sum(cmd[...,j]**2)).round(3) for j in range(7)])
```