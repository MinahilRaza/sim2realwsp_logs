HYPOTHESIS: robot0's joint controller is underdamped in the target (D halved at same K), so robot0's arm responds faster and overshoots; combined with the policy's learned feedback gains this produces large oscillations (4–8 cm) of robot0's gripper around its handle, preventing a stable grasp0 and tilting/displacing the pot so that robot1's grasp also fails.

Episode 0 shows robot0 reaching 4.3 cm at step 20 then swinging back out to 8.2 cm at step 35 and oscillating thereafter, never grasping; episode 7 shows robot0 grasping early but the pot being tilted so robot1 never grasps and the pot is dropped. To characterise the oscillation (axis, period, amplitude) I'll print robot0's gripper-to-handle vector components over time in ep 0 for both environments and compute the spectrum of robot0's eef velocity; then I'll measure the policy's robot0 feedback gain structure by counterfactual forward passes (how much the robot0 joint actions depend on the robot0 joint-velocity inputs and on the gripper0_to_handle0 inputs). If the policy's action responds negatively to joint velocity (acting as damping), amplifying that input pathway is a natural, physically justified fix.

```python
i=0
print("ep0 TARGET  gripper0_to_handle0 (x,y,z) and eef0 vel estimate")
for t in range(0,80,2):
    g = tg['obs'][i,t,13:16]; gtr = tr['obs'][i,t,13:16]
    print(f"{t:3d} target {g} |{np.linalg.norm(g):.3f}|   train {gtr} |{np.linalg.norm(gtr):.3f}|  a0tgt={tg['actions'][i,t,:7].round(2)}")
```