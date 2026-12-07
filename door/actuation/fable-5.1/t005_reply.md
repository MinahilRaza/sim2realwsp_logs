HYPOTHESIS: The target arm's actuation is delayed by 2 control steps and weaker (first-step response 0.64x, steady-state speed 0.8x of training, consistent with a lower-gain/more-damped joint controller plus latency), so the policy acts on stale state with ~35% less available joint torque, and in failures the handle stalls at ~1.1 rad before the latch releases.

The exact traces show the target joints stay perfectly still for the first two steps (qvel = 0) and then respond with a smaller first-step velocity (−0.056 vs −0.087 rad/s) and a lower plateau (−0.113 vs −0.144 rad/s), which matches a critically damped joint controller with kp ≈ 32 instead of 50 and a 2-step command latency (the training response, 0.0024 rad in the first 50 ms for a 0.05 rad target offset, matches kp = 50 exactly). The key question for the fix is whether the handle stall in the failing target episodes is a force limit (actions already saturated at ±1, so no weight edit can help) or a behavioural problem (the policy reduces effort or changes phase because of the stale/slow response). I will now inspect the handle-turning phase in failing target episodes: handle angle, hinge, eef distance, gripper command and the joint actions, and compare with the matched successful training episode at the same handle angles.

```python
np.set_printoptions(precision=3, suppress=True, linewidth=200)
e = 2
print('TARGET ep 2: t, handle, hinge, dist, grip_qpos, a[0:8]')
for t in list(range(40, 120, 4)) + list(range(120, 500, 40)):
    o = O_tg[e, t]; print(t, o[13].round(3), o[6].round(3), np.linalg.norm(o[10:13]).round(3), o[60:62].round(3), A_tg[e, t].round(2))
print('TRAIN ep 2')
for t in list(range(30, 110, 4)) + list(range(120, 260, 20)):
    o = O_tr[e, t]; print(t, o[13].round(3), o[6].round(3), np.linalg.norm(o[10:13]).round(3), o[60:62].round(3), A_tr[e, t].round(2))
```