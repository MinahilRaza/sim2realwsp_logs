HYPOTHESIS: the target environment has the door handle mounted at a different position/geometry relative to the door leaf (handle_pos offset differs by ~1-2 cm in x, y and z at t=0 while everything else is identical), so the policy's reach is mis-aimed or it grasps the lever at a different point.

Only handle_pos (and thus handle_to_eef_pos) differs at t=0; door position, arm state and gripper are identical. The handle z is constant 1.075 in training but varies with the episode (1.0738–1.0769) in the target, which suggests the handle offset in the door frame has changed in a way that interacts with the door's random yaw (e.g. the lever is longer/shorter or tilted, or the handle site sits elsewhere on the lever). I will compute the handle-to-door offset vector in both environments for all 20 matched episodes, estimate the door yaw per episode from the training offset, and express the target offset in the door frame to characterise the geometric change precisely. Then I will look at how the trajectories diverge over time (distance to handle, handle angle, hinge).

```python
hp_tr = o_tr[:,0,F['handle_pos']] - o_tr[:,0,F['door_pos']]
hp_tg = o_tg[:,0,F['handle_pos']] - o_tg[:,0,F['door_pos']]
print("train offsets (handle - door) first 20:\n", hp_tr)
print("target offsets:\n", hp_tg)
print("norm train", np.linalg.norm(hp_tr[:,:2],axis=1), "\nnorm target", np.linalg.norm(hp_tg[:,:2],axis=1))
# estimate yaw of door from train offset: angle of offset in xy
ang_tr = np.arctan2(hp_tr[:,1], hp_tr[:,0]); ang_tg = np.arctan2(hp_tg[:,1], hp_tg[:,0])
print("angle train", ang_tr); print("angle target", ang_tg); print("angle diff", ang_tg-ang_tr)
# all 100 training episodes: is the handle offset norm constant?
hp_all = tr['obs'][:,0,F['handle_pos']] - tr['obs'][:,0,F['door_pos']]
print("train all: xy norm min/max", np.linalg.norm(hp_all[:,:2],axis=1).min(), np.linalg.norm(hp_all[:,:2],axis=1).max(), "z", hp_all[:,2].min(), hp_all[:,2].max())
```