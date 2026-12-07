HYPOTHESIS: The target pot's body is larger (centre +1.4 cm, handles/rim +2.8 cm and 1.4 cm further out). The policy's mostly absolute approach jams the open grippers on the handle loop, and its absolute hold height leaves the taller pot's bottom marginal at 10 cm.

The equivariance test shows that moving all object inputs up by 2.8 cm changes the commanded grip-site z by only ~+3 mm/step (robot0) and +1.4 mm/step (robot1) during the approach. Shifting the robot's own perceived position (eef_pos or joint angles) changes the commands as much or more, and translating everything together changes them by 5–15 mm/step. The network is therefore far from translation-equivariant, so it cannot follow a vertical handle shift by itself. A fix should make each arm perceive itself and its handle consistently with the training geometry. The pot-size deviation is observable linearly: mean handle z minus pot z is 0.070 in training and 0.084 in target. To check candidate edits offline in closed loop during the free-space approach, I need a validated robot model. Next I'll inspect how the joint_vel and joint_acc observations relate to joint position differences, and how the finger positions respond to gripper commands.

```python
O_ = tr['obs']
q = O_[:, :, 19:26]; qd = O_[:, :, 40:47]; qdd = O_[:, :, 47:54]
dqs = np.diff(q, axis=1)*20
print('corr qd_t vs (q_t - q_{t-1})*20:', np.corrcoef(qd[:,1:30].ravel(), dqs[:,0:29].ravel())[0,1].round(4),
      ' vs (q_{t+1}-q_t)*20:', np.corrcoef(qd[:,0:30].ravel(), dqs[:,0:30].ravel())[0,1].round(4))
print('qd/dq ratio', (np.abs(qd[:,1:30]).mean()/np.abs(dqs[:,0:29]).mean()).round(3))
print('joint acc sample', qdd[0, :6, :3].round(3), 'std', qdd[:, :50].std().round(3))
print('acc vs diff qd*20 corr', np.corrcoef(qdd[:,1:30].ravel(), (np.diff(qd,axis=1)*20)[:,0:29].ravel())[0,1].round(3))
g = O_[:, :, 65:67]; ga = tr['actions'][:, :, 7]
print('gripper qpos sample ep0', np.c_[g[0,:30], ga[0,:30], O_[0,:30,67:69]].round(4)[::3])
print('eef quat ep0 first steps', O_[0, :3, 57:61].round(4), O_[0,:3,61:65].round(4))
```