HYPOTHESIS: The target gripper is weak (fingers stall under contact load and cannot hold against the handle), so finger 0 cannot open against handle contact; the policy, reading gripper opening mostly from finger 1, keeps sweeping or pushing into the handle (frictional jams in eps 5 and 14, pinned finger in eps 7 and 9) and later under-commands the pull (ep 1).

Run 89 shows the pinned states are a geometric error of the same kind as the frictional jams. At a sideways offset of 25-36 mm, successful approaches keep the handle 42 mm deep (5% quantile 34-37 mm), and the policy there commands a sideways sweep with a slight depth retreat. Every sustained pinned onset (target eps 7, 9; training eps 9, 53, 56) sits at 29-35 mm depth, deeper than 98-99% of that corridor. So the still-closed finger 0 runs into the handle during the sweep, and a depth retreat of roughly 1 cm would return the gripper to the nominal sweep path.

That supports one uniform rule, "finger 0 lagging and stalled → back off in depth", in place of the current exception that switches relief off in pinned states. The baseline resolves pinning only by chance: 57 steps in ep7 and 313 steps in ep9, which then succeeds with 3 steps to spare.

This run builds Q4, which is Q3 with the relay made independent of detector B (B still restores the baseline reading so the network's own closed-gripper reaction does not add an along-handle drift). It then checks which states gain relief, and compares the commands in pinned states in gripper coordinates under the original, Q3 and Q4. As a counterfactual it also imposes a freed, half-open finger 0 on real corridor states. Q4 is supported if pinned states get a depth retreat without along-handle drift, the relay stays off outside the entry phase, and corridor states with a freed, moving finger get the nominal sweep command rather than a forward push.

```python
import numpy as np
A, B, V, C = 61, 191, 215, 164
WQ4 = {n: WQ3[n].copy() for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']}
WQ4['W1'][C, B] = 0.0          # relay no longer vetoed by the pinned detector
WQ4['b1'][C] = -4.0            # relay pre-activation = 4*A - 4*V - 4 : on only if lagging (A=+1) and not moving (V=-1)
def fwd2(W, obs2d):
    x, pre0, h0, pre1, h1, o = policy_forward(W, obs2d)
    return h0, h1, np.clip(o, -1, 1)
res4 = {}
for env, obs, succ in [('target', otg, tg['success']), ('train', otr, tr['success'])]:
    E = obs.shape[0]
    h0, h1, a4 = fwd2(WQ4, obs.reshape(-1, 64)); h0 = h0.reshape(E, 500, -1); h1 = h1.reshape(E, 500, -1); a4 = a4.reshape(E, 500, 8)
    res4[env] = (h0, h1, a4)
    a3, a_o = out[env][2], out[env][4]
    on4, on3 = h1[:, :, C] > 0, out[env][1][:, :, C] > 0
    hg, hqv = obs[:, :, 6], obs[:, :, 13]
    print('%s: relay-on states Q3 %d -> Q4 %d ; episodes gaining relay states: %s' % (env, on3.sum(), on4.sum(),
          [(int(e), int((on4[e] & ~on3[e]).sum())) for e in np.where((on4 & ~on3).any(1))[0]]))
    print('   Q4 relay on by phase: entry |hq|<.15 %d, turn %d, pull (hinge .02-.3) %d, hold (hinge>.3) %d ; max |Q4-Q3| where relay state is equal: %.2e'
          % ((on4 & (np.abs(hqv) < 0.15) & (hg < 0.02)).sum(), (on4 & (np.abs(hqv) >= 0.15) & (hg < 0.02)).sum(), (on4 & (hg >= 0.02) & (hg <= 0.3)).sum(), (on4 & (hg > 0.3)).sum(),
             np.abs(a4 - a3)[on4 == on3].max()))
# commands in pinned states, gripper coordinates (depth x >0 = retreat, sideways y <0 = sweep towards handle, along-handle z)
print('\npinned states (B on): median command depth/sideways/along and a7')
for env, obs, eps in [('target', otg, [7, 9]), ('train', otr, [9, 53, 56])]:
    h0, h1, a4 = res4[env]; a3, a_r, a_o = out[env][2], out[env][3], out[env][4]
    for e in eps:
        m = h0[e, :, B] > 0
        f = lambda a: np.round(np.median(a[e][m][:, :7] @ J, 0) * 1, 2)
        print('  %s ep %2d (n %3d): original %s a7 %+.2f | reread-only %s | Q3 %s a7 %+.2f | Q4 %s a7 %+.2f | Q4 depth>0 share %.2f'
              % (env, e, m.sum(), f(a_o), np.median(a_o[e][m][:, 7]), f(a_r), f(a3), np.median(a3[e][m][:, 7]), f(a4), np.median(a4[e][m][:, 7]), ((a4[e][m][:, :7] @ J)[:, 0] > 0).mean()))
# reference scale: nominal sweep command and frictional-jam relief in the same units
h0, h1, a4 = res4['target']
m = h1[5, :, C] > 0
print('  reference target ep 5 jam: original %s -> Q4 %s' % (np.round(np.median(out['target'][4][5][m][:, :7] @ J, 0), 2), np.round(np.median(a4[5][m][:, :7] @ J, 0), 2)))

# counterfactual on REAL corridor states (successful approaches, y 25-36 mm, depth > 38): impose a freed finger 0 at several stages
cor_tr = m_tr & (hl_tr[:, :, 1] > 25) & (hl_tr[:, :, 1] < 36) & (hl_tr[:, :, 0] > 38)
cor_tg = m_tg & (hl_tg[:, :, 1] > 25) & (hl_tg[:, :, 1] < 36) & (hl_tg[:, :, 0] > 38)
S = np.concatenate([otr[cor_tr], otg[cor_tg]])
print('\ncorridor states (n %d): nominal fingers f0 q50 %.4f ; original command %s a7 %+.2f' % (len(S), np.median(S[:, 60]), np.round(np.median(fwd2(orig, S)[2][:, :7] @ J, 0), 2), np.median(fwd2(orig, S)[2][:, 7])))
for f0v, f1v, v0v, lab in [(0.000, -0.020, 0.00, 'finger 0 closed and stalled (would be pinned)'), (0.004, -0.025, 0.05, 'freed, moving at cap'), (0.012, -0.033, 0.05, 'freed, moving'),
                           (0.020, -0.038, 0.05, 'half open, moving'), (0.030, -0.039, 0.05, 'nearly open, moving'), (0.020, -0.038, 0.00, 'half open, stalled'), (0.039, -0.039, 0.00, 'both open')]:
    S2 = S.copy(); S2[:, 60] = f0v; S2[:, 61] = f1v; S2[:, 62] = v0v; S2[:, 63] = 0.0
    h0c, h1c, ac = fwd2(WQ4, S2); _, _, ao = fwd2(orig, S2)
    print('   f0 %.3f f1 %+.3f v0 %.2f (%-44s): Q4 cmd %s a7 %+.2f relay-on share %.2f | original cmd %s a7 %+.2f'
          % (f0v, f1v, v0v, lab, np.round(np.median(ac[:, :7] @ J, 0), 2), np.median(ac[:, 7]), (h1c[:, C] > 0).mean(), np.round(np.median(ao[:, :7] @ J, 0), 2), np.median(ao[:, 7])))
```