HYPOTHESIS: The target gripper is weak (fingers stall under contact load and cannot hold against the handle), so finger 0 jams on the handle face while the policy, reading gripper opening mostly from finger 1, keeps pushing forward (eps 5, 14) and later under-commands the pull because finger 1 reads "closed on nothing" (ep 1).

Run 83 shows two different situations inside Q's relay windows. In ep6 (steps 41-55) finger 0 is stalled at 0.019-0.024 with speed near zero while the original policy pushes at -1.2 to -1.6; relief is appropriate there and Q and Q3 agree. From step 56 the finger frees itself and opens at the 0.05 m/s cap, and the baseline entry succeeds; Q still commands a near-maximum retreat (+1.8), whereas Q3 lets the policy continue.

In ep7 the finger is pinned for about 50 steps (pinned detector B on, baseline behaviour kept) and released at step 86. Q's 9-10 relay steps there fall while the released finger is opening freely, so that retreat is unnecessary and perturbs an episode that already succeeds. The output was cut before the rest of ep7, ep9 and ep16.

This run prints only the relay-on rows (±2 steps) for eps 7, 9 and 16, plus the summed finger-0 speed statistics in relay-on states. If Q's extra relay states are all at finger speed near the cap, i.e. the finger is already recovering, Q3's "relieve only while stalled" rule is the better design and I will switch to it.

```python
import numpy as np
a_orig, rq, aq, r3, a3 = res['target']
for e in [7, 9, 16]:
    on = np.where((rq[e] > 0.5) | (r3[e] > 0.5))[0]
    keep = sorted(set(int(t) for o in on for t in range(max(o - 2, 0), min(o + 3, 500))))
    first_open = int(np.argmax(hinge[e] > 0.3)) if (hinge[e] > 0.3).any() else -1
    print('\n== target ep %d: door first > 0.3 rad at step %d ; steps with hinge > 0.3: %d ; final hinge %.3f' % (e, first_open, int((hinge[e] > 0.3).sum()), hinge[e, -1]))
    print('  t | f0      f1      v0   | lag mm | dist mm hq   | depth orig Q   Q3  | relay Q Q3')
    prev = None
    for t in keep:
        if prev is not None and t != prev + 1:
            print('  ...')
        prev = t
        print(' %3d | %+.4f %+.4f %+.3f | %5.1f | %5.1f %+.2f | %+.2f %+.2f %+.2f | %+.2f %+.2f'
              % (t, f0[e, t], f1[e, t], v0[e, t], -(f0[e, t] + f1[e, t]) * 1000, d_h[e, t] * 1000, hq[e, t],
                 depth_cmd(a_orig[e, t]), depth_cmd(aq[e, t]), depth_cmd(a3[e, t]), rq[e, t], r3[e, t]))

# finger-0 speed in the relay-on states of each candidate, successes only vs the two persistent jams
s = tg['success'].astype(bool)
for nm, r in [('Q', rq), ('Q3', r3)]:
    on = r > 0.5
    vs, vj = np.abs(v0[s][on[s]]), np.abs(v0[~s][on[~s]])
    print('\n%s relay-on states in target successes: n %d, finger-0 speed q25 %.3f q50 %.3f q75 %.3f, share faster than 0.03 m/s: %.2f'
          % (nm, vs.size, *np.quantile(vs, [0.25, 0.5, 0.75]), (vs > 0.03).mean()))
    print('%s relay-on states in target failures (eps 5, 14): n %d, finger-0 speed q50 %.3f q90 %.3f q99 %.3f, share faster than 0.03 m/s: %.3f'
          % (nm, vj.size, *np.quantile(vj, [0.5, 0.9, 0.99]), (vj > 0.03).mean()))
# the velocity detector of Q3: read its row to recall threshold and width
UV = 215
row = WQ3['W0'][UV]; nz = np.where(np.abs(row) > 1e-9)[0]
print('\nQ3 velocity unit %d reads obs' % UV, nz, 'weights', np.round(row[nz], 3), 'bias', np.round(WQ3['b0'][UV], 3))
sd = np.sqrt(NORM['obs_var'] + NORM['epsilon']) if isinstance(NORM, dict) else None
if sd is not None:
    for j in nz:
        print('   obs %d: mean %.5f std %.5f -> weight per raw unit %.2f' % (j, NORM['obs_mean'][j], sd[j], row[j] / sd[j]))
```