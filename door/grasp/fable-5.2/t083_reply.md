HYPOTHESIS: The target gripper is weak (fingers stall under contact load and cannot hold against the handle), so finger 0 jams on the handle face while the policy, reading gripper opening mostly from finger 1, keeps pushing forward (eps 5, 14) and later under-commands the pull because finger 1 reads "closed on nothing" (ep 1).

Run 82 shows both candidates leave 11 of 17 successful target episodes with no relay activity at all, and their relay-off deviation from the original is practically the same (0.063 vs 0.064). In the two persistent jams they are identical (ep5: 455 states, ep14: 51 states). They differ only in currently successful episodes: Q's relay is on for 60 states (longest run 18, eps 6, 7, 9, 16) against 24 for Q3 (longest run 10).

The most surprising case is ep9, where Q switches the relief on for 10 steps at step 344, late in an episode that already succeeds. I need to see whether that could cost the success through a thin time margin, and what the finger is doing in those windows. This run prints the time series around the relay windows of eps 6, 7, 9 and 16: finger positions and speed, handle and hinge angles, and the depth command under the original, Q and Q3. If the fingers are already catching up at the speed cap in those windows, the relief is unnecessary there and Q3's veto is the safer design. If the finger is stalled, Q's relief is doing the right thing.

```python
import numpy as np
print('J', np.shape(J), 'ux', np.shape(ux))
print('ux:', np.round(ux, 3))
print('WQ  W2[:,164]:', np.round(WQ['W2'][:, 164], 3), ' WQ3 W2[:,164]:', np.round(WQ3['W2'][:, 164], 3))
a_orig, rq, aq, r3, a3 = res['target']
# depth command along ux (projection of the 7 arm actions on the unit joint direction ux), in action units
uxn = ux / np.linalg.norm(ux)
def depth_cmd(a):
    return a[..., :7] @ uxn
hinge, hq = otg[:, :, 6], otg[:, :, 13]
f0, f1, v0 = otg[:, :, 60], otg[:, :, 61], otg[:, :, 62]
d_h = np.linalg.norm(otg[:, :, 10:13], axis=-1)
for e in [6, 7, 9, 16]:
    on = np.where((rq[e] > 0.5) | (r3[e] > 0.5))[0]
    t0, t1 = max(on.min() - 4, 0), min(on.max() + 6, 499)
    first_open = int(np.argmax(hinge[e] > 0.3)) if (hinge[e] > 0.3).any() else -1
    print('\n== target ep %d (success %d): door first > 0.3 rad at step %d ; final hinge %.3f ; window %d..%d' % (e, tg['success'][e], first_open, hinge[e, -1], t0, t1))
    print('  t | f0     f1     v0(m/s) | lag(mm) | dist(mm) hq   hinge | depth cmd orig  Q    Q3 | a7 orig Q Q3 | relay Q Q3')
    for t in range(t0, t1 + 1):
        print(' %3d | %.4f %.4f %+.3f | %5.1f | %5.1f %.2f %.3f | %+.2f %+.2f %+.2f | %+.2f %+.2f %+.2f | %.2f %.2f'
              % (t, f0[e, t], f1[e, t], v0[e, t], -(f0[e, t] + f1[e, t]) * 1000, d_h[e, t] * 1000, hq[e, t], hinge[e, t],
                 depth_cmd(a_orig[e, t]), depth_cmd(aq[e, t]), depth_cmd(a3[e, t]), a_orig[e, t, 7], aq[e, t, 7], a3[e, t, 7], rq[e, t], r3[e, t]))
```