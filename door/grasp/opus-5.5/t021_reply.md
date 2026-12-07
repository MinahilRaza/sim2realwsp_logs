HYPOTHESIS: The target gripper's fingers are weak and slow (force-limited, about 0.05 m/s). The policy's grasp needs finger 1 to open past the handle lever. Successful training grasps show the handle crossing finger 1's position (around step 54 in episode 0) and the lever being nudged by 0.05–0.15 rad. The weak target finger often can't, and the hand gets stuck in the hover/jam attractor.

In successful training grasps the hand first slides along its local x axis until the handle is level (x ≈ 0, y ≈ +0.041). Then, as the fingers open, the handle moves from local y +0.04 to about -0.01 while finger 1 passes it, and the handle angle rises slightly. So finger 1 sweeps past the lever and needs some force to do it. The open question is what gets the jammed target episodes out (7 at step 86, 16 around step 70, 9 around step 300). If they escape when the arm moves the hand back or sideways, an edit that adds clearance would reproduce the escape systematically. If they escape when the handle angle drifts back to about 0, the hover is set by the handle state instead. I'll trace target episodes 16 and 9 and the escape of episode 7 in the gripper frame.

```python
print('target ep 16'); trace_local(Ot,At,16,range(24,84,3))
print('target ep 7 escape'); trace_local(Ot,At,7,range(76,122,3))
```