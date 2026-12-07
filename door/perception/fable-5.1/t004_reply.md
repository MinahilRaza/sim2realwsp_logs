HYPOTHESIS: in the target environment the handle's position relative to the door leaf is perturbed per episode (offset differs by up to ~2 cm in x/y/z, with a random component), so the observed handle_to_eef_pos aims the gripper at a different point and the grasp/turn can fail.

The handle-to-door offset is exactly constant across all 100 training episodes (xy norm 0.1118, z −0.025), but in the target it varies per episode (xy norm 0.111–0.124, z −0.020 to −0.033, angle shifted by −0.04 to −0.15 rad). It could be a per-episode geometric change (handle mounted at a random place or a longer lever) or per-step observation noise on handle_pos. I will check whether the offset is constant within an episode over the first ~50 steps (before contact) and how it evolves afterwards; a constant per-episode offset means a geometric change, a jittering one means sensor noise. I will also start comparing the trajectories (distance to handle, handle_qpos, hinge_qpos, gripper) between matched episodes to see where the failures occur.

```python
off_tg = o_tg[:,:,F['handle_pos']] - o_tg[:,:,F['door_pos']]
off_tr = o_tr[:,:,F['handle_pos']] - o_tr[:,:,F['door_pos']]
print("target: std of offset over first 40 steps per episode (x,y,z):")
print(off_tg[:, :40].std(axis=1))
print("train: std of offset over first 40 steps:", off_tr[:,:40].std(axis=1).max())
# step-to-step jitter
print("target step-to-step abs diff mean (first 40 steps):", np.abs(np.diff(off_tg[:,:40],axis=1)).mean())
print("ep0 target offset steps 0..10:\n", off_tg[0,:10])
print("ep0 target offset steps 100..110:\n", off_tg[0,100:110])
print("ep0 train offset steps 100..110:\n", off_tr[0,100:110])
```