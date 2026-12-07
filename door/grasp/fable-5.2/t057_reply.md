HYPOTHESIS: The policy times its lateral approach and advance for the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 gets pinned beside the handle or butts on its face while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The helper rebuild with 4 cm matches the patched variant I tested to machine precision. The 2.5 cm rebuild reproduces the saved W0 and b0 exactly and W1/b1 to within 0.004, so the construction is understood and reproducible. Before saving the 4 cm version I state the offline checks it must pass. First, wherever the detector is off it must act like the re-read-only policy (deviation near zero), in both data sets and in every phase. Second, in the hold and pull phases the pull command must equal that of the saved edit, since only the finger re-read acts there. Third, in all lag states the commanded depth motion must be zero or a retreat, with the gripper commanded open. I will tabulate action changes against the original by task phase for both environments, the pull and turn rates, and the detector-off deviation. Passing all three means the stronger injection changes behaviour only in the jam situations it is meant for.

```python
def phase_masks(O):
    t = np.arange(500)[None, :].repeat(O.shape[0], 0)
    hq_ = O[:, :, 13]; hg_ = O[:, :, 6]
    return {
        'approach(t<30)': (t < 30) & (hq_ < 0.15) & (hg_ < 0.02),
        'entry(hq<.15)': (t >= 30) & (hq_ < 0.15) & (hg_ < 0.02),
        'turn(.15-1.3)': (hq_ >= 0.15) & (hq_ < 1.3) & (hg_ < 0.02),
        'pull(hinge<.3)': ((hq_ >= 1.3) | (hg_ >= 0.02)) & (hg_ < 0.3),
        'hold(hinge>.3)': hg_ >= 0.3,
    }
def acts(Wd, O):
    return np.clip(policy_forward(Wd, O.reshape(-1, 64))[5], -1, 1).reshape(O.shape[0], 500, 8)
cands = {'orig': WORIG_, 'reread-only': WRE_, 'saved(2.5cm)': WFULL_, 'new(4cm)': Wnew}
for nm, O in [('TRAIN', Otr), ('TARGET', Otg)]:
    A_ = {k: acts(Wd, O) for k, Wd in cands.items()}
    det = gate_val(Wnew, O.reshape(-1, 64)).reshape(O.shape[0], 500)
    pm = phase_masks(O)
    print(nm)
    print('  phase            n      | mean|dA| vs orig: reread, saved, new | det>0.5 frac | pull_rate x1e3 (orig, reread, saved, new) | turn_rate x1e3 (orig, new) | a7 (orig,new)')
    for pn, m in pm.items():
        if m.sum() == 0: continue
        d = [np.linalg.norm(A_[k][m] - A_['orig'][m], axis=1).mean() for k in ['reread-only', 'saved(2.5cm)', 'new(4cm)']]
        pr = [1000 * pull_rate(A_[k][m]).mean() for k in cands]
        trn = [1000 * (0.05 * A_[k][m][:, :7] @ g_turn).mean() for k in ['orig', 'new(4cm)']]
        print('  %-15s %6d | %.3f %.3f %.3f | %.3f | %6.2f %6.2f %6.2f %6.2f | %6.2f %6.2f | %+.2f %+.2f' % (pn, m.sum(), d[0], d[1], d[2], (det[m] > 0.5).mean(), pr[0], pr[1], pr[2], pr[3], trn[0], trn[1], A_['orig'][m][:, 7].mean(), A_['new(4cm)'][m][:, 7].mean()))
    off = det < 0.02
    dv = np.linalg.norm(A_['new(4cm)'] - A_['reread-only'], axis=2)
    print('  new vs reread-only where detector<0.02: n=%d mean %.4f q99 %.4f max %.4f ; where det>0.5: n=%d mean %.3f' % (off.sum(), dv[off].mean(), np.quantile(dv[off], .99), dv[off].max(), (det > 0.5).sum(), dv[det > 0.5].mean()))
    lagm = det > 0.5
    xo = local_disp(A_['orig'][lagm])[:, 0]; xs = local_disp(A_['saved(2.5cm)'][lagm])[:, 0]; xn = local_disp(A_['new(4cm)'][lagm])[:, 0]
    print('  lag states (det>0.5): depth cmd mean orig %+.1f saved %+.1f new %+.1f ; frac retreat-or-zero (x>-3): orig %.2f saved %.2f new %.2f ; a7 new mean %+.2f' % (xo.mean(), xs.mean(), xn.mean(), (xo > -3).mean(), (xs > -3).mean(), (xn > -3).mean(), A_['new(4cm)'][lagm][:, 7].mean()))
```