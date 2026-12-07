HYPOTHESIS: The target gripper is weak (fingers stall under contact load and cannot hold against the handle), so finger 0 cannot open against handle contact; the policy, reading gripper opening mostly from finger 1, keeps pushing into the handle (eps 5, 14) and later under-commands the pull because finger 1 reads "closed on nothing" (ep 1).

Run 90 shows that Q4 would give a clean depth retreat in pinned states (+0.68, sweep preserved, no along-handle drift), but I am rejecting it because of what the geometry in runs 88-89 implies. The low pinned cases (target ep9, training eps 9 and 56) start about 10 mm low along the handle (z about -6 against a corridor median of +5). Training ep9 has the same initial state as target ep9; there the strong finger frees itself early (step 113), the sweep ends at z of -10 to -12, and the open gripper is blocked short of the handle until the end, as also happens in training ep56. In the target, the weak finger stays pinned while z drifts up to +6, and the late release then succeeds.

So an early release from that geometry leads to the dead end in both recorded cases, and Q4 would likely turn ep9-type episodes into failures. Q3 stays as the submitted edit: relief only for a lagging, stalled, non-pinned finger, with pinned states left to the baseline behaviour.

The last part I have not re-verified in this session is the pull, which is the ep1 failure. This run fits a data model of how joint motion opens the door (hinge change against joint position change over all pull phases) and uses it to measure the commanded door-opening rate at hold under the original, reread-only and Q3 networks. The re-read is confirmed if ep1's command rises to the level of episodes that keep the door at the 0.4 rad limit, and if the gripper command keeps its sign in hold.

```python
import numpy as np
# data model: hinge change per step as a linear function of joint position change, fitted on pull phases (door moving, both envs)
def pull_pairs(obs):
    hg = obs[:, :, 6]
    dq = obs[:, 1:, 14:21] - obs[:, :-1, 14:21]
    dh = hg[:, 1:] - hg[:, :-1]
    m = (hg[:, :-1] > 0.03) & (hg[:, :-1] < 0.37) & (np.abs(dh) > 1e-4)
    return dq[m], dh[m]
dq1, dh1 = pull_pairs(otr); dq2, dh2 = pull_pairs(otg)
g_tr = np.linalg.lstsq(dq1, dh1, rcond=None)[0]; g_tg = np.linalg.lstsq(dq2, dh2, rcond=None)[0]
g = np.linalg.lstsq(np.concatenate([dq1, dq2]), np.concatenate([dh1, dh2]), rcond=None)[0]
r2 = lambda dq, dh, gg: 1 - ((dh - dq @ gg) ** 2).sum() / ((dh - dh.mean()) ** 2).sum()
print('door-opening direction g (rad hinge per rad joint):', np.round(g, 3), '| R2 train %.3f target %.3f | cosine(train fit, target fit) %.3f | n %d, %d'
      % (r2(dq1, dh1, g), r2(dq2, dh2, g), g_tr @ g_tg / np.linalg.norm(g_tr) / np.linalg.norm(g_tg), len(dh1), len(dh2)))
pull = lambda a: (a[..., :7] * 0.05) @ g * 1000   # commanded door opening, mrad per step

a_q3, a_r, a_o = out['target'][2], out['target'][3], out['target'][4]
hg = otg[:, :, 6]
print('\nTARGET hold (hinge > 0.3), per episode: final hinge | f0 f1 at end | commanded opening (mrad/step) original, reread-only, Q3 | a7 original, Q3')
for e in range(20):
    m = hg[e] > 0.3
    if e == 1:
        m = (hg[e] > 0.25)
    if m.sum() == 0:
        print('  ep %2d: never open (final hinge %.3f)' % (e, hg[e, -1])); continue
    print('  ep %2d succ %d: final hinge %.3f max %.3f | f0 %.4f f1 %+.4f | %6.1f %6.1f %6.1f | a7 %+.2f %+.2f | n %d'
          % (e, tg['success'][e], hg[e, -1], hg[e].max(), otg[e, -1, 60], otg[e, -1, 61], pull(a_o[e][m]).mean(), pull(a_r[e][m]).mean(), pull(a_q3[e][m]).mean(),
             a_o[e][m][:, 7].mean(), a_q3[e][m][:, 7].mean(), m.sum()))
mh = hg > 0.3
at_lim = mh & (hg > 0.395); below = mh & (hg <= 0.395)
print('  target hold, door at limit (>0.395): original %.1f, Q3 %.1f (n %d) | door open but below limit: original %.1f, Q3 %.1f (n %d)'
      % (pull(a_o[at_lim]).mean(), pull(a_q3[at_lim]).mean(), at_lim.sum(), pull(a_o[below]).mean(), pull(a_q3[below]).mean(), below.sum()))
print('  a7 sign in target hold: original >0 share %.3f, Q3 >0 share %.3f' % ((a_o[mh][:, 7] > 0).mean(), (a_q3[mh][:, 7] > 0).mean()))
# training reference
a_q3t, a_rt, a_ot = out['train'][2], out['train'][3], out['train'][4]
hgt = otr[:, :, 6]; mht = hgt > 0.3
print('\nTRAIN hold: commanded opening original %.1f, reread-only %.1f, Q3 %.1f | at limit: original %.1f | per-episode q05 q50 q95 of original: %s | fingers f0 %.4f f1 %+.4f | a7>0 share original %.3f Q3 %.3f'
      % (pull(a_ot[mht]).mean(), pull(a_rt[mht]).mean(), pull(a_q3t[mht]).mean(), pull(a_ot[mht & (hgt > 0.395)]).mean(),
         np.round(np.quantile([pull(a_ot[e][mht[e]]).mean() for e in range(100) if mht[e].sum() > 20], [0.05, 0.5, 0.95]), 1),
         np.median(otr[mht][:, 60]), np.median(otr[mht][:, 61]), (a_ot[mht][:, 7] > 0).mean(), (a_q3t[mht][:, 7] > 0).mean()))
# pull phase (door moving, hinge 0.02-0.3): does the re-read change the opening command there?
for nm, obs, ao, aq in [('target', otg, a_o, a_q3), ('train', otr, a_ot, a_q3t)]:
    mp = (obs[:, :, 6] > 0.02) & (obs[:, :, 6] <= 0.3)
    print('%s pull phase: commanded opening original %.1f, Q3 %.1f | fingers f0 %.4f f1 %+.4f (median)' % (nm, pull(ao[mp]).mean(), pull(aq[mp]).mean(), np.median(obs[mp][:, 60]), np.median(obs[mp][:, 61])))
```