HYPOTHESIS: the policy approaches the cube at an almost constant speed (2.3 mm/step) and closes at a nearly fixed time (about step 87) with almost no dependence on how far it still has to go (raw a7 changes only 0.0037 per mm of g2c z), so any episode where the hand is still far from the cube at that moment closes too early.

The raw a7 ramps from -0.45 to +0.44 over the 12 steps before closing while the hand descends at a constant 2.3 mm/step; shifting g2c z by 10 mm moves a7 by only 0.04. The closing is therefore keyed to the trajectory phase (cube_pos, gripper_qpos, joint_vel), not to the actual distance. To see whether descent speed is a saturated action or something I could scale up, I'll look at the raw and clipped arm actions during the descent (steps 20-80) and at the geometry at the descent start, including how much distance remains at step 60 for the episodes that close high.

```python
# descent-phase actions (raw, unclipped) for train eps
rawA = policy_forward(Wd, tr['obs'].reshape(-1,60))[-1].reshape(100,500,8)
print('descent steps 30..70: mean raw action per joint', rawA[:,30:70].mean((0,1)).round(2))
print('   frac |raw|>1 per joint', (np.abs(rawA[:,30:70])>1).mean((0,1)).round(2))
print('   mean raw action at steps 10,20,40,60,80:'); 
for t in [10,20,40,60,80]: print('   t',t, rawA[:,t].mean(0).round(2))
# remaining distance at step 60 vs z_c at close, across train eps
d60 = tr['obs'][:,60,9]*1000; x60 = tr['obs'][:,60,7]*1000
print('corr(g2c_z at 60, z_c at close) = %.2f ; corr(|g2c| at 60, z_c) = %.2f'%(np.corrcoef(d60, C.z_c)[0,1], np.corrcoef(np.linalg.norm(tr['obs'][:,60,7:10],axis=1), C.z_c)[0,1]))
print('g2c z at t=0: mean %.1f mm std %.1f ; z at 60: mean %.1f std %.1f'%(tr['obs'][:,0,9].mean()*1000, tr['obs'][:,0,9].std()*1000, d60.mean(), d60.std()))
# which initial quantities predict z_c at close? cube z0, eef z0, g2c x,y at t=0
X0 = np.column_stack([tr['obs'][:,0,7]*1000, tr['obs'][:,0,8]*1000, tr['obs'][:,0,9]*1000, tr['obs'][:,0,2]*1000, tr['obs'][:,0,45]*1000,tr['obs'][:,0,46]*1000])
for i,n in enumerate(['g2c_x0','g2c_y0','g2c_z0','cube_z0','eef_x0','eef_y0']): print(n, 'corr with z_c: %.2f'%np.corrcoef(X0[:,i], C.z_c)[0,1], ' with tc: %.2f'%np.corrcoef(X0[:,i], C.tc)[0,1])
```