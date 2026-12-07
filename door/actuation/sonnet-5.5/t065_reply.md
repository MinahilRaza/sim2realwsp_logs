The start-up velocities support a common controller change, since all five measurable joints follow the same pattern:

| Joint | Target/train start-up velocity |
|---|---|
| j0 | 0.89 |
| j1 | 0.84 |
| j2 | 0.82 |
| j3 | 0.76 |
| j4 | 0.74 |

So the arm-wide stiffness drop, not a single joint, explains the weaker response, and j2 and j3 are not exceptions. A uniform gain on joints 0–6 is therefore justified, and the gripper row stays untouched.

On the critical frames of the failing episodes, the original policy saturates j1 in only 29% of frames, with mean clipped actions j0 0.70, j1 0.77, j4 −0.41 and j5 0.59. At g = 1.75 j1 is saturated in 81% of frames and the means become j0 0.99, j1 0.95, j4 −0.71, j5 0.85, which equals or exceeds the successful episodes in the same h window (0.78, 0.97, −0.26, 0.43). This is the offline check for the gain edit: push levels at the critical frames should reach at least the successes' levels.

Before committing I'll quantify the other candidate, delay anticipation (extrapolating posture inputs by the 2-step delay). I'll use two measures: an oracle that feeds the policy the true state 2 steps ahead, and a W0-implementable version using q + τ·dq. If both change the outputs by far less than the gain does, the delay is not what drives these stalls.

```python
Wc = {n: load(n) for n in NAMES}
def clipped(o): return np.clip(np.asarray(policy_forward(Wc, o)[5]), -1, 1)
# oracle: policy sees obs[t+2] (the state its action will actually meet)
O_now = tg['obs'][:, :-2].reshape(-1,64); O_fut = tg['obs'][:, 2:].reshape(-1,64)
a_now, a_fut = clipped(O_now), clipped(O_fut)
print('oracle 2-step lookahead: mean |delta a| (j0-6)', np.round(np.abs(a_fut-a_now)[:, :7].mean(0),3), ' overall %.3f' % np.abs(a_fut-a_now)[:, :7].mean())
# W0-implementable extrapolation: q += tau*dq, sin/cos first-order
tau = 0.1
def extrap(o):
    o2 = o.copy(); q = o[:,14:21]; dq = o[:,35:42]
    o2[:,14:21] = q + tau*dq
    o2[:,21:28] = o[:,21:28] - o[:,28:35]*tau*dq
    o2[:,28:35] = o[:,28:35] + o[:,21:28]*tau*dq
    return o2
a_ex = clipped(extrap(O_now))
print('q+tau*dq extrapolation : mean |delta a| (j0-6)', np.round(np.abs(a_ex-a_now)[:, :7].mean(0),3), ' overall %.3f' % np.abs(a_ex-a_now)[:, :7].mean())
# compare to the effect of the gain edit g=1.75 on the same frames
a_g = np.clip(1.75*np.asarray(policy_forward(Wc, O_now)[5])[:, :7], -1, 1)
print('gain g=1.75            : mean |delta a| (j0-6)', np.round(np.abs(a_g-a_now[:, :7]).mean(0),3), ' overall %.3f' % np.abs(a_g-a_now[:, :7]).mean())
# effect on j1 in the critical frames
Pc_now = clipped(crit)[:,1]; Pc_fut_ex = clipped(extrap(crit))[:,1]
print('critical frames j1: orig %.2f ; extrapolated %.2f ; gain1.75 %.2f' % (Pc_now.mean(), Pc_fut_ex.mean(), np.clip(1.75*Pc[:,1],-1,1).mean()))
# how big is the posture lead already visible at the plateau: dq at stall
print('typical |dq| in critical frames (rad/s):', np.round(np.abs(crit[:,35:42]).mean(0),3), ' -> shift tau*dq (rad):', np.round(tau*np.abs(crit[:,35:42]).mean(0),4))
```