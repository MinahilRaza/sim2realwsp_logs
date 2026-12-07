HYPOTHESIS: in the target the arm is slower and lags (2-step dead time, half stiffness), and the policy reads the low joint velocities/accelerations of the slow arm as "arrived at the carton", so it issues the sustained close command far too early (hand 7–14 cm above the carton centre and off-centre instead of 5.7 cm and centred), and the closing fingers then push the carton or miss it.

The timing table confirms the coordination failure: in training the sustained close begins at a median 5.7 cm above the carton centre and 0.9 cm horizontal offset (grasp 3–8 steps later), while in the target it begins at 7–14 cm height, sometimes at step 5–18 with the hand 13–35 cm away. I will now test the proposed mechanism with counterfactual forward passes: on target observations before the (premature) close, scale the joint_vel and joint_acc inputs by 1.5–2.5 (as if the arm moved at training speed) and check whether the gripper command turns to "open"; conversely, on training observations in the approach, scale them down by 0.5–0.7 and check whether the close command appears prematurely. If both hold, the velocity/acceleration pathway into the gripper decision is the causal link.

```python
def act_scaled(obs, sv=1.0, sa=1.0, W=W):
    o = obs.copy(); o[...,35:42] = (o[...,35:42]-0)*sv; o[...,42:49] *= sa
    return policy_act(W, o)
# target: windows t in [t_close-10, t_close+10] for each ep; fraction of steps with a7>0
print('TARGET: mean a7 around premature close, scaled velocity/acc inputs')
for e in range(20):
    tsc = int(dtg.t_close[e]); 
    if tsc<0: continue
    o = tg['obs'][e, max(tsc-5,0):tsc+10]
    res = [np.mean(act_scaled(o, sv, sa)[:,7]) for sv,sa in [(1,1),(1.5,1),(2,1),(1,1.5),(1,2.5),(1.5,1.5),(2,2.5)]]
    print(e, 'dz_close %.3f'%dtg.dz_close[e], np.round(res,2))
print('TRAIN: mean a7 in window 15 steps before close, scaled down inputs')
for e in range(10):
    tsc = int(dtr.t_close[e]); o = tr['obs'][e, max(tsc-15,0):tsc-3]
    res = [np.mean(act_scaled(o, sv, sa)[:,7]) for sv,sa in [(1,1),(0.7,1),(0.5,1),(1,0.7),(1,0.4),(0.7,0.7),(0.5,0.4)]]
    print(e, np.round(res,2))
```