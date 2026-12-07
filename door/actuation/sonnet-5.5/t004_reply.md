HYPOTHESIS: the arm responds less strongly to the same action in the target (a weaker or slower actuator, or a smaller effective action scale), so the policy's turn/pull pushes are under-delivered.

Step 0 observations are identical and so are the step 0 actions, yet the joint positions already differ at step 1. That means the same command produces different motion, which points to the arm dynamics rather than the door. The crude regression gains are lower in the target (e.g. 0.083 vs 0.12 on joint 0). The cleanest test is step 0→1, where the action is identical and there is no contact. I'll compare the joint displacement, velocity and acceleration after the first action for each joint across all 20 matched episodes, and then repeat it for steps 1→2 where the actions differ slightly.

```python
q_tr, q_tg = O_tr[:,:,jp], O_tg[:,:,jp]
jv = OBS_FIELDS['joint_vel']; ja = OBS_FIELDS['joint_acc']
for t in [0]:
    dtr = q_tr[:,t+1]-q_tr[:,t]; dtg = q_tg[:,t+1]-q_tg[:,t]
    print('actions equal at t=0:', np.abs(A_tr[:,t]-A_tg[:,t]).max())
    print('dq train mean', np.round(dtr.mean(0),4))
    print('dq tgt   mean', np.round(dtg.mean(0),4))
    print('ratio tg/tr  ', np.round(dtg.mean(0)/dtr.mean(0),3))
    print('per-ep ratio j0', np.round(dtg[:,0]/dtr[:,0],2))
    print('vel1 ratio', np.round(O_tg[:,t+1,jv].mean(0)/O_tr[:,t+1,jv].mean(0),3))
    print('acc1 ratio', np.round(O_tg[:,t+1,ja].mean(0)/O_tr[:,t+1,ja].mean(0),3))
    print('a0 mean', np.round(A_tr[:,0,:7].mean(0),3))
# more careful: dq_{t+1}/ (0.05 a_t) in early steps where gripper far from door (first 10 steps) using per-step ratios
for t in range(0,6):
    dtr = (q_tr[:,t+1]-q_tr[:,t]); dtg=(q_tg[:,t+1]-q_tg[:,t])
    atr = 0.05*A_tr[:,t,:7]; atg=0.05*A_tg[:,t,:7]
    r_tr = (dtr*atr).sum(0)/(atr*atr).sum(0); r_tg=(dtg*atg).sum(0)/(atg*atg).sum(0)
    print(t, 'tr', np.round(r_tr,2), 'tg', np.round(r_tg,2))
# gripper
gq = OBS_FIELDS['gripper_qpos']
print('gripper qpos t=0..10 tr', np.round(O_tr[:,:11,60].mean(0),4))
print('gripper qpos t=0..10 tg', np.round(O_tg[:,:11,60].mean(0),4))
```