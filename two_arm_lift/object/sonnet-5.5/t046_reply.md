HYPOTHESIS: The pot body is 1.2x larger, so the handles are 2.8 cm higher and 1.4 cm farther out. The gripper starts only about 5 cm above the bar (8 cm in training) and about 8 cm inward of it, and it descends at its trained rate before moving outward. The outer finger lands on the bar and the gripper gets stuck. Run 45 found this in 60% of robot0 and 35% of robot1 target approaches, against 10% and 5% in training.

Run 45 confirmed the landing mechanism holds across episodes, not just seed 0. It also showed that training approaches entering bar height at a similar inward offset rarely get stuck, because they still have height to spare. So the difference is the reduced vertical clearance, not a wrong aim. The key question for the fix is whether the policy's early approach is closed-loop on the observed handle position (gripper_to_handle, handle_xpos) or largely open-loop from proprioception.

Next I'll estimate the arm's joint-to-gripper Jacobian at the start pose from training data: a linear model of the data. I'll use it to turn joint actions into commanded gripper velocities. Then I'll test counterfactually how the commanded velocity changes when the observed handle is shifted the way the target shifts it.

If the response is strong and in the right direction (rising when the handle appears higher), the policy is closed-loop, and the fix should amplify or adjust that pathway. If the response is weak, the descent is effectively open-loop, and the fix needs to act on the units that drive it.

```python
# 1) Jacobian of eef position wrt joint pos near the home pose, from early training steps (model of data)
def fitJ(D, r, tmax=25):
    q = D['obs'][:, :tmax+1, 19+50*r:26+50*r]; p = D['obs'][:, :tmax+1, 54+50*r:57+50*r]
    dq = (q[:,1:]-q[:,:-1]).reshape(-1,7); dp = (p[:,1:]-p[:,:-1]).reshape(-1,3)
    J,res,_,_ = np.linalg.lstsq(dq, dp, rcond=None)   # dp = dq @ J
    pred = dq@J; r2 = 1-((dp-pred)**2).sum(0)/((dp-dp.mean(0))**2).sum(0)
    # tracking: dq_{t} vs 0.05*a_t
    a = D['actions'][:, :tmax, 8*r:8*r+7].reshape(-1,7)*0.05
    gain = (dq*a).sum(0)/(a*a).sum(0)
    return J, r2, gain
J0,r20,gn0 = fitJ(tr,0); J1,r21,gn1 = fitJ(tr,1)
print('R2 robot0', r20.round(3), 'robot1', r21.round(3))
print('tracking gain per joint r0', gn0.round(2), 'r1', gn1.round(2))
W = current_weights()
def cmd_vel(obs, W, r, J):
    out = policy_act(W, obs)
    return (0.05*out[..., 8*r:8*r+7]) @ J     # commanded eef displacement per step (world)
# 2) counterfactual: shift handle r by delta (world), consistently in handle_xpos and gripper_to_handle
def shift_handle(obs, r, delta):
    o = obs.copy()
    hs = slice(7,10) if r==0 else slice(10,13); gs = slice(13,16) if r==0 else slice(16,19)
    o[..., hs] += delta; o[..., gs] += delta
    return o
O = tr['obs'][:, 0:15].reshape(-1,119)
for r,J in [(0,J0),(1,J1)]:
    base = cmd_vel(O,W,r,J)
    for nm,dl in [('z+2.8cm',[0,0,0.028]),('y-1.4cm(r0 out)' if r==0 else 'y+1.4cm(r1 out)',[0,-0.014 if r==0 else 0.014,0]),('x+2cm',[0.02,0,0])]:
        dv = cmd_vel(shift_handle(O,r,np.array(dl)),W,r,J) - base
        print(f'robot{r} handle shift {nm}: mean d(cmd eef step) {dv.mean(0).round(4)} | base step {base.mean(0).round(4)}')
```