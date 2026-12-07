HYPOTHESIS: The target joint controller is about 0.55× as stiff with a 2-step action delay, so the policy's torque is roughly halved. On low-yaw doors, j1's push has already faded by the time the handle reaches the latch region (h ≈ 1.0–1.15), where the most force is needed, so h plateaus near 1.1 rad.

The start-up velocities show one common change across joints (target/train 0.74–0.89 for j0–j4), and at g = 1.75 the critical-frame push in the failing episodes reaches the level of the successful ones. I'm resending the delay-anticipation comparison. It tests two things: an oracle that feeds the policy the true state 2 steps ahead, and a W0-implementable extrapolation q + τ·dq. Both are compared with the gain edit on the same target frames, including j1 in the critical frames. If anticipation changes the actions by far less than the gain does, the delay is not what drives these stalls, and the gain is the principal edit.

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