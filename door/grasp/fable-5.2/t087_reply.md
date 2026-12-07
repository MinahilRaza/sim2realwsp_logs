HYPOTHESIS: The target gripper is weak (fingers stall under contact load and cannot hold against the handle), so finger 0 jams on the handle face while the policy, reading gripper opening mostly from finger 1, keeps pushing forward (eps 5, 14) and later under-commands the pull because finger 1 reads "closed on nothing" (ep 1).

Q3 is now saved as the current edit, with a copy in `/work/best_4`. Run 86 shows that with all gates off (8742 target and 48601 training states) Q3 deviates from the reread-only network by 0.008-0.010 per arm joint, with the gripper sign differing in 0.2-0.3% of states, so the three repurposed units cost almost nothing in normal operation. In pinned states Q3 is closer to the original policy than the reread-only network is (0.045 vs 0.119), which was the intent.

The remaining weak point is ep14, the marginal jam. Its relay is on for only 51 steps, and earlier notes say the net retreat there is smaller (+11 against +32 in ep5), because the network's raw push is larger and the handle starts to turn, which closes the handle-angle gate. In closed loop only the onset matters, since relief there should free the finger before the handle turns. This run prints ep14 around the jam onset and ep5 at its onset, with gate values and raw pre-clip depth output. If Q3 commands retreat or zero from the first stalled steps in both, the fix covers both recorded jam failures; if ep14's onset still shows a forward push, the gate or the relief size needs adjusting.

```python
import numpy as np
A, B, V, C = 61, 191, 215, 164
h0q, h1q, a_q3, a_r, a_o = out['target']
def raw_out(W, obs):
    x, pre0, h0, pre1, h1, o = policy_forward(W, obs.reshape(-1, 64))
    return o.reshape(obs.shape[0], 500, 8)
raw_o, raw_q = raw_out(orig, otg), raw_out(WQ3, otg)
for e, (t0, t1) in [(14, (44, 112)), (5, (38, 60))]:
    print('\n== target ep %d (failure): final hinge %.3f, max hq %.2f' % (e, hinge[e, -1], np.abs(hq[e]).max()))
    print('  t | f0     f1      v0    | lag mm | dist mm  hq   | depth orig  Q3 | raw depth orig  Q3 | a7 orig Q3 | gates A  B  V  relay')
    for t in range(t0, t1 + 1):
        if e == 14 and 70 < t < 96 and t % 4:
            continue
        print(' %3d | %.4f %+.4f %+.3f | %5.1f | %5.1f %+.2f | %+.2f %+.2f | %+.2f %+.2f | %+.2f %+.2f | %+.2f %+.2f %+.2f %+.2f'
              % (t, f0[e, t], f1[e, t], v0[e, t], -(f0[e, t] + f1[e, t]) * 1000, d_h[e, t] * 1000, hq[e, t],
                 a_o[e, t, :7] @ uxn, a_q3[e, t, :7] @ uxn, raw_o[e, t, :7] @ uxn, raw_q[e, t, :7] @ uxn, a_o[e, t, 7], a_q3[e, t, 7],
                 h0q[e, t, A], h0q[e, t, B], h0q[e, t, V], h1q[e, t, C]))
# ep14 later: what keeps the relay off after step ~103?
e = 14
for t in [110, 130, 160, 200, 300, 400, 499]:
    lagmm = -(f0[e, t] + f1[e, t]) * 1000
    thr = 3.5 + 6.25 * hq[e, t] + 37.5 * hinge[e, t]
    print(' ep14 t %3d: f0 %.4f f1 %+.4f lag %5.1f mm | hq %+.2f hinge %.3f -> A threshold %.1f mm | dist %.1f mm | depth orig %+.2f Q3 %+.2f | relay %+.2f'
          % (t, f0[e, t], f1[e, t], lagmm, hq[e, t], hinge[e, t], thr, d_h[e, t] * 1000, a_o[e, t, :7] @ uxn, a_q3[e, t, :7] @ uxn, h1q[e, t, C]))
```