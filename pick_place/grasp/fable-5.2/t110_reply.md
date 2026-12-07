HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the pre-closing fingers do not catch the carton during the descent; the hand is therefore not braked at grasp height, runs on until the palm bumps the carton top, and that stop triggers firm close and lift together with the fingers still too wide; the release also finishes ~13 steps late.

The input-gain alternative is rejected on numbers. With the slow gripper the arrival window falls to 73% at gain 1.5 and 54% at gain 2.0 (against 89% for the saved output-row edit), with more blocked and more late arrivals, and it does not protect the training environment either (46-55% with the fast gripper, against 51%). It also changes arm commands slightly more (sign changes on joints 1 and 3 in 5.0-6.5% of approach steps against 4.0%). So the saved edit stays: approach offset +0.9 through the phase units, release advance 2.0 through units 2 and 76. What I have not yet quantified is how much the release advance buys. Using the per-episode advances on training carries and the hover drift measured in the target recordings, I will estimate where the carton is let go and lands for the original policy and for the edit in the target environment, and count how many releases come within 2.5 cm of a compartment edge on the far side (late) and on the entry side (early).

```python
def predict_release(Wd, label, lag_tg=20, lag_tr=7):
    rows = []
    for _, r in Rt.iterrows():
        e = int(np.where(trD['seed'] == r.seed)[0][0]); trv = int(ls_all[(True, int(r.seed))]); to = int(r.t_open)
        a_new = a7_of(Wd, trD, e); tn = to
        for t in range(trv + 6, to + 1):
            if (a_new[t:t+3] < 0).all(): tn = t; break
        adv = to - tn; extra = (lag_tg - lag_tr) - adv           # steps later (+) or earlier (-) than the training release point along the arm path
        mp = trD['obs'][e, :, 7:10]; trel = to + lag_tr
        if extra <= 0:
            x, y, z = mp[trel + extra]; v = np.linalg.norm(mp[trel+extra, :2] - mp[trel+extra-3, :2])/3; dirv = (mp[trel+extra, :2] - mp[trel+extra-3, :2])/(3*v + 1e-9)
        else:
            x, y, z = mp[trel]; x = x - 0.0074*min(extra, 5) - 0.003*max(extra - 5, 0)      # hover drift measured in target recordings (run 86): -7.4 mm/step for 5 steps, then -3 mm/step
            v = 0.0074 if extra <= 5 else 0.003; dirv = np.array([-1.0, 0.0])
        xl, yl = x + dirv[0]*v*2.4, y + dirv[1]*v*2.4                                       # travel during the ~0.12 s fall
        rows.append(dict(adv=adv, extra=extra, x_rel=x, y_rel=y, x_land=xl, y_land=yl))
    df = pd.DataFrame(rows); m = 0.025
    far_edge = (df.x_land < -0.095 + m) | (df.y_land > 0.28 - m); entry_edge = (df.x_land > 0.10 - m) | (df.y_land < 0.035 + m)
    print('%-22s release vs training point: median %+.0f steps (p10 %+.0f, p90 %+.0f) | release x med %.3f, land x med %.3f [p10 %.3f, p90 %.3f], land y med %.3f [p10 %.3f, p90 %.3f] | within 25 mm of far edge or beyond: %.2f ; of entry edge or before: %.2f ; both clear: %.2f'
          % (label, df.extra.median(), df.extra.quantile(.1), df.extra.quantile(.9), df.x_rel.median(), df.x_land.median(), df.x_land.quantile(.1), df.x_land.quantile(.9), df.y_land.median(), df.y_land.quantile(.1), df.y_land.quantile(.9),
             far_edge.mean(), entry_edge.mean(), (~far_edge & ~entry_edge).mean()))
    return df
print('compartment x [-0.095, 0.10], y [0.035, 0.28]; training (fast gripper) landing for reference: x med %.3f, y med %.3f' % (Rt.mx_end.median(), Rt.my_end.median()))
pr0 = predict_release(W0d, 'original, slow gripper')
for kp in [1.5, 2.0, 2.5, 3.0]:
    _ = predict_release(build(0.9, kp), 'edit kappa %.1f, slow' % kp)
prF = predict_release(We, 'SAVED edit, slow')
# the same edit in the training environment (lag 7): release is earlier than the training point by the full advance
_ = predict_release(We, 'SAVED edit, FAST', lag_tg=7)
```