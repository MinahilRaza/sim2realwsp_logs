HYPOTHESIS: The target's lower joint stiffness and 2-step command latency let handle-contact forces deflect the arm's redundant joints during the turn; the policy reads this deflected posture (via eef orientation and joint angles) as "door already opening" and withdraws joint-1 effort, stalling the handle at ~1.1 rad.

The counterfactuals localise the suppression of a[1]: replacing only the eef_quat/eef_quat_site inputs in the target stall observations with training-turn values raises a[1] from 0.11 to 0.71, replacing joint_pos/cos/sin raises it to 0.30, and replacing everything except handle/hinge restores the training turn action (a[1] = 0.99); the stall posture (joint 1 = 1.01, joint 5 = 3.63) lies beyond even the training pulling-phase posture (0.72, 3.50) where a[1] is normally reduced to 0.35. Next I will trace the turn onset window (reach → handle 0.3) in ep 2 for both environments, step by step, to see how the deflection develops (which joints move against their commands) and whether the gripper orientation drifts, because this determines whether a gain (stiffness) compensation or a delay compensation is the right causal fix.

```python
np.set_printoptions(precision=3, suppress=True, linewidth=220)
e = 2
print('TRAIN ep2: t handle | q0 q1 q2 q5 q6 | a0 a1 a2 a3 a5 a6 | quat_site[2] | grip')
for t in range(36, 80, 3):
    o = O_tr[e, t]; print(t, o[13].round(3), '|', o[[14,15,16,19,20]], '|', A_tr[e, t, [0,1,2,3,5,6]], '|', o[58].round(3), '|', o[60:62])
print('TARGET ep2')
for t in range(56, 125, 3):
    o = O_tg[e, t]; print(t, o[13].round(3), '|', o[[14,15,16,19,20]], '|', A_tg[e, t, [0,1,2,3,5,6]], '|', o[58].round(3), '|', o[60:62])
```