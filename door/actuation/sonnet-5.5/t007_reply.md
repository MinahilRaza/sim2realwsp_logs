HYPOTHESIS: the target environment applies actions with about a 2-step latency (and a somewhat weaker or slower arm response), which de-synchronises the policy's closed loop; the failures are probably where this breaks the grasp-and-turn sequence.

For joints 0, 1 and 3 the best-fitting delay is 0 in training and 2 in the target (e.g. joint 0: R² 0.9930 at delay 0 in training, 0.9948 at delay 2 in the target). Together with the exactly-zero motion for the first two steps and the late gripper onset, this suggests a 2-step action delay. Now I need to see how this breaks the task. I'll compare timelines of a matched episode that succeeds in training but fails in the target (episode 2), and one that succeeds in both (episode 0): handle angle, hinge, distance to the handle, and the gripper action and finger position.

```python
def timeline(O, A, R, e, ts):
    for t in ts:
        d = np.linalg.norm(O[e,t,10:13])
        print(f't={t:3d} d={d:.3f} h2e={np.round(O[e,t,10:13],3)} handle={O[e,t,13]:.2f} hinge={O[e,t,6]:.3f} grip_q={np.round(O[e,t,60:62],3)} a_grip={A[e,t,7]:+.2f} r={R[e,t]:.2f}')
ts = list(range(0,60,6))+list(range(60,500,30))
print('== TRAIN ep2'); timeline(O_tr,A_tr,tr['rewards'][:20],2,ts)
print('== TARGET ep2'); timeline(O_tg,A_tg,tg['rewards'],2,ts)
```