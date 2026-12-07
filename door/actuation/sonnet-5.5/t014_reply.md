HYPOTHESIS: the delayed and weaker arm response de-synchronises the closed loop during the approach and the turn, so the arm drifts into a different joint configuration (q0, q1, q2 each 0.2-0.4 rad away from the training solution) at which the policy's output saturates and stalls the handle at about 1.1 rad.

In the failing target episodes the arm sits in a different joint configuration (q0 0.53 against 0.21, q1 0.98 against 0.61) even though the end-effector pose relative to the handle is almost the same. So the failure is not simply a weak push in the same pose: the arm drifts along its redundant directions into a configuration the policy handles poorly, with joints 2 and 3 saturated at +1. I'll trace where this divergence starts in episode 2 (target fail, train success), looking at joint positions and the policy's pre-clip outputs over time, and compare with a target-success episode (episode 0).

```python
def traj(O, A, e, ts):
    for t in ts:
        print(f't={t:3d} q={np.round(O[e,t,14:21],2)} a={np.round(A[e,t,:7],2)} handle={O[e,t,13]:.2f}')
ts=[0,10,20,30,40,50,60,70,80,90,100,120,140,160,200,240]
print('TRAIN ep2'); traj(O_tr,A_tr,2,ts)
print('TARGET ep2 (fail)'); traj(O_tg,A_tg,2,ts)
print('TARGET ep0 (success)'); traj(O_tg,A_tg,0,ts)
print('TRAIN ep0'); traj(O_tr,A_tr,0,ts)
```