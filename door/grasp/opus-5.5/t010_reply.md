HYPOTHESIS: The target gripper's finger actuators are much weaker (force-limited). When the hand reaches the handle and the policy commands "open", a finger touching the handle can't open against the contact, as in episode 7 where finger 1 stayed at 0.000 for 50 steps. The hand then jams beside the handle and the grasp is delayed, sometimes forever, as in episodes 5 and 14.

Episode 7 shows the mechanism directly. From step 34 the policy commands open: in the target finger 2 opens to -0.038 but finger 1 stays at 0.000 until step 86. The hand sits about 3 cm from the handle (h2e ≈ [+0.027, -0.029]) and the handle turns back toward 0. In training both fingers open together and the grasp forms by step 50. Finger 1 is evidently pressed against the handle by the arm and is too weak to open against that load. To decide which policy pathway to edit, I first need the gripper actuation model, since a7 might act through its sign (an integrated finger target) or its magnitude. I'll print the free-motion stretch of a training episode to check whether finger motion follows sign(a7) or a7 itself.

```python
i=0
for t in range(0,40):
    print(t, f'a7 {A[i,t,7]:+.2f}  q1 {O[i,t,60]:.4f} dq1 {O[i,t+1,60]-O[i,t,60]:+.4f}  | tg a7 {At[i,t,7]:+.2f} q1 {Ot[i,t,60]:.4f} dq1 {Ot[i,t+1,60]-Ot[i,t,60]:+.4f}  d {np.linalg.norm(O[i,t,h2e]):.3f}')
```