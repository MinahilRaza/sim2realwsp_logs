HYPOTHESIS: The target gripper's fingers move ~2.5-3x slower. The policy's grasp and release are arm-timed routines without a wait for finger contact or release. At grasp it lifts before contact. At release it opens on the move, and the carton comes free ~10 steps later and further along the path, which is fatal when the open command already comes late along the path (seeds 4 and 17).

Run 25 rules out a gripper-state misreading for the late open. Replacing the target's holding gap (0.040/0.038) and finger velocity with training-typical values changes a7 by at most ~0.1-0.2, and the open still comes at carton x ≈ -0.04 to -0.07. The late open comes from the carry trajectory (arm-state driven), and the slow release makes it fatal. Both failure modes need the arm to hold while the fingers are in transit, since the trained policy has no such mechanism. To design a hold that cooperates with the policy, I need to know what its actions look like just before the lift (descent at the bottom) versus during the lift. For training grasps I'll compute the mean joint actions over steps g-4..g and g+1..g+5. I'll fit local linear models of eef x/y/z motion from actions near grasp, so I can express the descend and lift patterns as hand motions and derive a "pure vertical" joint direction. That decides whether a hold signal should push the policy's own momentum units back to their pre-lift state, or add a fixed downward or hold push at the output.

```python
Xa=[];Y=[]
for k in range(100):
    g=grasp_on[k]
    if g<10: continue
    for t in range(max(0,g-20), min(498,g+20)):
        Xa.append(tr['actions'][k,t,:7]); Y.append(tr['obs'][k,t+2,49:52]-tr['obs'][k,t+1,49:52])
Xa=np.array(Xa); Y=np.array(Y)
lin = LinearRegression().fit(Xa,Y); print('eef xyz from actions R2 per axis', [round(LinearRegression().fit(Xa,Y[:,i]).score(Xa,Y[:,i]),2) for i in range(3)])
J = lin.coef_  # 3x7, m per step per unit action (includes momentum effects loosely)
print('J (mm/step per unit action):\n', np.round(J*1000,2))
A_pre=np.array([tr['actions'][k,g-4:g+1,:7].mean(0) for k,t,g in ons]); A_post=np.array([tr['actions'][k,g+1:g+6,:7].mean(0) for k,t,g in ons])
A_pre2=np.array([tr['actions'][k,grasp_on[k]-4:grasp_on[k]+1,:7].mean(0) for k in range(100) if grasp_on[k]>10])
A_post2=np.array([tr['actions'][k,grasp_on[k]+1:grasp_on[k]+6,:7].mean(0) for k in range(100) if grasp_on[k]>10])
print('mean action g-4..g :', A_pre2.mean(0).round(2), ' -> eef mm/step', (J@A_pre2.mean(0)*1000).round(2))
print('mean action g+1..g+5:', A_post2.mean(0).round(2), ' -> eef mm/step', (J@A_post2.mean(0)*1000).round(2))
print('std across episodes pre', A_pre2.std(0).round(2), ' post', A_post2.std(0).round(2))
```