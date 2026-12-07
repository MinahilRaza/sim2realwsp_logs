HYPOTHESIS: The target gripper is weak (fingers stall under contact load and cannot hold against the handle), so finger 0 cannot open against handle contact while the policy keeps pushing (eps 5, 14), and in the hold the handle pushes finger 0 to its limit while finger 1 closes on nothing, which the policy reads as a closed gripper and answers with a weak pull (ep 1).

Run 95 supports the friction picture and confirms that the saved edit equals Q3. In ep5 the finger position follows the sideways offset closely (correlation 0.986 over 440 steps). The tip's position on the handle, f0 minus y, stays at 9.4 mm with a spread of 0.34 mm over steps 60-250 while the finger itself moves more than twice as much, so the tip is stuck at one spot on the handle face under the arm's push. Stalled fingers free themselves when that position reaches about 22 mm (target ep14 at 22.1 mm, training ep36 at 22.3 mm), which is the far edge of the handle; ep5 needs another 10-12 mm of finger travel, about 5 steps once the tip is unloaded.

One phase I have not re-checked in this session is the handle turn. The fingers are already asymmetric in the target there, so the re-read changes what the policy sees, and it must not weaken the turning motion. This run fits a data model of handle rotation against joint motion and compares the commanded turning rate, phase by phase, for the original and Q3 in both environments. The edit is safe if Q3's turning command in the target turn phase is at least as strong as the original's and close to the training level.

```python
import numpy as np
# data model: handle-angle change per step as a linear function of joint position change (turn phase, door still closed, both envs)
def turn_pairs(obs):
    hqv = np.abs(obs[:, :, 13]); hgv = obs[:, :, 6]
    dq = obs[:, 1:, 14:21] - obs[:, :-1, 14:21]
    dh = hqv[:, 1:] - hqv[:, :-1]
    m = (hqv[:, :-1] > 0.15) & (hqv[:, :-1] < 1.4) & (hgv[:, :-1] < 0.02) & (np.abs(dh) > 1e-3)
    return dq[m], dh[m]
dqa, dha = turn_pairs(otr); dqb, dhb = turn_pairs(otg)
gt = np.linalg.lstsq(np.concatenate([dqa, dqb]), np.concatenate([dha, dhb]), rcond=None)[0]
r2f = lambda dq, dh: 1 - ((dh - dq @ gt) ** 2).sum() / ((dh - dh.mean()) ** 2).sum()
print('handle-turn direction (rad handle per rad joint):', np.round(gt, 2), '| R2 train %.3f target %.3f (n %d, %d)' % (r2f(dqa, dha), r2f(dqb, dhb), len(dha), len(dhb)))
turn = lambda a: (a[..., :7] * 0.05) @ gt * 1000  # commanded handle turning, mrad/step
for nm, obs, succ in [('target', otg, tg['success']), ('train', otr, tr['success'])]:
    a_q3, a_r, a_o = out[nm][2], out[nm][3], out[nm][4]
    hqv = np.abs(obs[:, :, 13]); hgv = obs[:, :, 6]
    s = succ.astype(bool)[:, None] & np.ones_like(hqv, dtype=bool)
    print('\n%s (successful episodes): handle-angle band | n | fingers f0, f1 median (mm) | commanded turn original, reread-only, Q3 (mrad/step) | commanded door opening original, Q3 | a7>0 share original, Q3' % nm)
    for lo, hi in [(0.15, 0.5), (0.5, 1.0), (1.0, 1.4), (1.4, 1.6)]:
        m = s & (hqv >= lo) & (hqv < hi) & (hgv < 0.02)
        print('   |hq| %.2f-%.2f | %5d | %5.1f %+5.1f | %6.1f %6.1f %6.1f | %6.1f %6.1f | %.2f %.2f'
              % (lo, hi, m.sum(), np.median(obs[m][:, 60]) * 1000, np.median(obs[m][:, 61]) * 1000, turn(a_o[m]).mean(), turn(a_r[m]).mean(), turn(a_q3[m]).mean(),
                 pull(a_o[m]).mean(), pull(a_q3[m]).mean(), (a_o[m][:, 7] > 0).mean(), (a_q3[m][:, 7] > 0).mean()))
    # timing proxy: per-episode relative change of the commanded turn over the whole turn phase
    rel = []
    for e in np.where(succ.astype(bool))[0]:
        m = (hqv[e] >= 0.15) & (hqv[e] < 1.4) & (hgv[e] < 0.02)
        if m.sum() > 10:
            rel.append(turn(a_q3[e][m]).mean() / turn(a_o[e][m]).mean())
    print('   per-episode ratio Q3/original of commanded turn over the turn phase: min %.2f median %.2f max %.2f (n %d)' % (np.min(rel), np.median(rel), np.max(rel), len(rel)))
# saved Q (best_3) vs kernel WQ: which entries differ (book-keeping for the notes)
b3 = {n: np.load('/work/best_3/%s.npy' % n) for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']}
print('\nbest_3 (saved Q) vs kernel WQ: differing entries', {n: int((b3[n] != WQ[n]).sum()) for n in b3}, '| best_3 W2[7,164] %.3f, WQ W2[7,164] %.3f' % (b3['W2'][7, 164], WQ['W2'][7, 164]))
```