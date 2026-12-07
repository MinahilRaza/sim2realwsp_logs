HYPOTHESIS: the target's pot-position sensor fault (+9.8 mm world-x bias plus about 3 mm white noise) is still my best explanation. But the open-loop counterfactual shows that removing bias and noise on the recorded failure states barely changes robot0's gripper command. The failure therefore comes from an earlier divergence of the arm trajectory, which leaves robot0's hand in a place where the policy does not close, and not from a direct misreading at closing time.

Debiasing or denoising the recorded target states changed a7 by only about 0.05. In seeds 37 and 43 the hand is already in a state where the policy keeps the gripper open (a7 about -0.3 to -0.6) while the training twin closed (about +0.85). The cause is in the trajectory before step 25, or in something other than the sensor. Since the initial states and the arm dynamics are identical, any joint-trajectory divergence before contact must come from action differences. I will measure when the robot0 and robot1 joint trajectories start to diverge between target and twin (mean |Δq| per step). I will also check whether that divergence starts before any contact with the pot, which would pin it on the observation corruption, or only after contact, which would point to a physical change in the pot (contact, friction, handle geometry, mass).

```python
dq0 = np.abs(f(O_tg,'robot0_joint_pos') - f(O_tr[seeds],'robot0_joint_pos')).max(-1)
dq1 = np.abs(f(O_tg,'robot1_joint_pos') - f(O_tr[seeds],'robot1_joint_pos')).max(-1)
dpot_true = np.linalg.norm(uniform_filter1d(f(O_tg,'pot_pos'),9,axis=1)-bias_vec - f(O_tr[seeds],'pot_pos'),axis=-1)
print('step: median max|dq0| , max|dq1| (rad), median pot pos diff (mm, smoothed+debiased)')
for t in [1,3,5,8,10,13,16,20,25,30,40]:
    print(t, np.round(np.median(dq0[:,t]),4), np.round(np.median(dq1[:,t]),4), np.round(np.median(dpot_true[:,t])*1000,1))
# eef path difference vs time for failure eps
de0 = np.linalg.norm(f(O_tg,'robot0_eef_pos')-f(O_tr[seeds],'robot0_eef_pos'),axis=-1)
print('robot0 eef diff mm, per episode at steps 10,15,20,25,30:')
for k in range(20): print(seeds[k], tg['success'][k], np.round(de0[k,[10,15,20,25,30]]*1000,0))
```