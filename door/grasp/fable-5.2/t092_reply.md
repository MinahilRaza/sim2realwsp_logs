HYPOTHESIS: The target gripper is weak (fingers stall under contact load and cannot hold against the handle), so finger 0 cannot open against handle contact while the policy keeps pushing (eps 5, 14), and in the hold the handle pushes finger 0 to its limit while finger 1 closes on nothing, which the policy reads as a closed gripper and answers with a weak pull (ep 1).

Run 91 confirms the pull part with an independent measure, a data-fitted map from joint motion to door opening (R² 0.95 in training, 0.91 in the target). Under the original network, failed ep1 has the lowest commanded opening of all target episodes (67 mrad/step). Episodes resting below the 0.4 rad limit command 74-90, those at the limit 89-146, and the training hold averages 115.5. With Q3, ep1 rises to 108 and every target episode is at or above 100, inside the training range, while the gripper command keeps its closing sign in 99.9% of hold states.

One thing still needs ruling out for the diagnosis: 7 of 18 opened target doors rest below the limit, which could also come from a different door (stiffer or more damped hinge) rather than only from the loose grip. This run compares the door itself between environments on matched episodes: resting angle against commanded opening, time from 0.05 to 0.30 rad, opening speed against command, and the time taken to turn the handle. If the target door opens as fast as the training door for the same command, the door is unchanged and the low resting angles come from the weak grip. If it is systematically slower or needs a higher command, there is a second difference I must report.

```python
import numpy as np
a_ot, a_og = out['train'][4], out['target'][4]
hgt, hgg = otr[:, :, 6], otg[:, :, 6]
# 1. resting angle vs commanded opening, training
rows = []
for e in range(100):
    m = hgt[e] > 0.3
    if m.sum() > 20:
        rows.append((pull(a_ot[e][m]).mean(), hgt[e, -1], otr[e, -1, 60], otr[e, -1, 61]))
rows = np.array(rows)
print('TRAIN hold: episodes %d | resting below 0.395: %d | commanded opening of those: %s | resting angle of the 10 lowest-command episodes: %s (commands %s)'
      % (len(rows), (rows[:, 1] < 0.395).sum(), np.round(rows[rows[:, 1] < 0.395, 0], 0), np.round(rows[np.argsort(rows[:, 0])[:10], 1], 3), np.round(np.sort(rows[:, 0])[:10], 0)))
print('   train hold fingers at end: f0 q05 %.4f q50 %.4f q95 %.4f | f1 q05 %+.4f q50 %+.4f q95 %+.4f' % (*np.quantile(rows[:, 2], [0.05, 0.5, 0.95]), *np.quantile(rows[:, 3], [0.05, 0.5, 0.95])))

# 2. door opening dynamics on matched episodes
def first_cross(h, thr):
    i = np.where(h > thr)[0]
    return int(i[0]) if len(i) else -1
print('\nmatched episodes: step at which hinge passes 0.05 / 0.30, duration ; handle: step |hq| passes 0.3 / 1.0')
dur_tr, dur_tg = [], []
for e in range(20):
    r = []
    for hg_, ob in [(hgt[e], otr[e]), (hgg[e], otg[e])]:
        t05, t30 = first_cross(hg_, 0.05), first_cross(hg_, 0.30)
        hqa = np.abs(ob[:, 13]); h03, h10 = first_cross(hqa, 0.3), first_cross(hqa, 1.0)
        r.append((t05, t30, (t30 - t05) if t05 >= 0 and t30 >= 0 else -1, h03, h10, (h10 - h03) if h03 >= 0 and h10 >= 0 else -1))
    if r[0][2] > 0: dur_tr.append(r[0][2])
    if r[1][2] > 0: dur_tg.append(r[1][2])
    print('  ep %2d train: door %3d/%3d (%3d steps), handle %3d/%3d (%3d) | target: door %3d/%3d (%3d steps), handle %3d/%3d (%3d)' % (e, *r[0], *r[1]))
print('  door 0.05->0.30 duration: train median %.0f (n %d), target median %.0f (n %d)' % (np.median(dur_tr), len(dur_tr), np.median(dur_tg), len(dur_tg)))

# 3. opening speed vs command while the door moves (hinge 0.05-0.30): realised mrad/step per commanded mrad/step
for nm, obs, ao in [('train', otr, a_ot), ('target', otg, a_og)]:
    h = obs[:, :, 6]; dh = (h[:, 1:] - h[:, :-1]) * 1000
    m = (h[:, :-1] > 0.05) & (h[:, :-1] < 0.30)
    c = pull(ao[:, :-1])[m]; d = dh[m]
    slope = (c * d).sum() / (c * c).sum()
    print('%s door moving (0.05-0.30): n %d | realised opening mean %.2f mrad/step | commanded mean %.1f | ratio realised/commanded %.4f | handle angle median %.2f | fingers f0 %.4f f1 %+.4f'
          % (nm, m.sum(), d.mean(), c.mean(), slope, np.median(np.abs(obs[:, :-1, 13][m])), np.median(obs[:, :-1, 60][m]), np.median(obs[:, :-1, 61][m])))
# 4. handle spring: handle angle held during hold
for nm, obs in [('train', otr), ('target', otg)]:
    mh = obs[:, :, 6] > 0.3
    print('%s hold: handle angle |hq| q05 %.2f q50 %.2f q95 %.2f | local handle offset y (finger axis) q50 %.1f mm' % (nm, *np.quantile(np.abs(obs[mh][:, 13]), [0.05, 0.5, 0.95]),
          np.median((hl_tr if nm == 'train' else hl_tg)[mh][:, 1])))
```