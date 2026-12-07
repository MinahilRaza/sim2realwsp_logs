HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge); the lift itself is partly triggered by finger closing speed, so in some target episodes the reversal also comes late and the hand pushes into the carton.

The training recordings give a clear tolerance on the early side. Episodes whose fingers narrowed below 60 mm 8-20 steps before the reversal succeeded 19 of 19, episodes with only 8-20 mm clearance when passing the carton top succeeded 19 of 19, and episodes with an opening of 60-72 mm fifteen steps before the reversal succeeded 30 of 30, against 86% for wider openings. Only very early closing (more than 20 steps, or below 60 mm at 15 steps before) shows carton pushing (tilt 11-16 degrees) and 83% success. So moderate pre-closing is safe and even beneficial, and the limits to respect are: opening at least 60 mm fifteen steps before reversal, first narrowing no earlier than 20 steps, clearance at least 8 mm. I will now score offsets from 0.6 to 1.0 (with the kappa 2.0 release gate) against the late-side criterion (gap to grasp opening at reversal) and these early-side limits, under three gripper speeds around the fitted one (15% slower, fitted, 20% faster), to pick an offset that is not tuned to one speed estimate.

```python
def score_delta(delta, kappa, s, beta=B_TG, gamma=G_TG):
    Wd = build(delta, kappa)
    Ws, A7s, ARMs = replay(Wd, trD, eps_v, TMAX, s=s, beta=beta, gamma=gamma, w_floor=None)
    n = len(eps_v); gap = np.zeros(n); w15 = np.zeros(n); k60 = np.zeros(n); marg = np.zeros(n); gap3 = np.zeros(n)
    for i, e in enumerate(eps_v):
        trv = int(trev_v[i]); o = trD['obs'][e]
        gap[i] = Ws[i, trv] - gw_v[i]; gap3[i] = Ws[i, trv+3] - gw_v[i]; w15[i] = Ws[i, trv-15]
        seg = Ws[i, max(trv-40, 0):trv+6]; hit = np.where(seg < 60)[0]; k60[i] = (min(40, trv) - hit[0]) if len(hit) else -5
        dtop = o[:, 51] - (o[:, 9] + 0.08); above = np.where(dtop[:trv] > 0.012)[0]; tc = int(above[-1]) + 1 if len(above) else 0
        marg[i] = Ws[i, tc] - gw_v[i]
    return dict(delta=delta, s=s, gap_med=np.median(gap), late5=(gap > 5).mean(), late10=(gap > 10).mean(), late10_at_rev3=(gap3 > 10).mean(), squeezing=(gap <= 0).mean(),
                early_w15lt60=(w15 < 60).mean(), early_k60gt20=(k60 > 20).mean(), clear_lt8=(marg < 8).mean(), k60_med=np.median(k60), w15_med=np.median(w15))
res = []
for s_ in [0.050, S_TG, 0.071]:
    for dl in [0.0, 0.6, 0.7, 0.8, 0.9, 1.0]:
        res.append(score_delta(dl, 2.0 if dl > 0 else 0.0, s_))
res.append(score_delta(0.0, 0.0, S_TR, beta=B_TR, gamma=G_TR)); res[-1]['delta'] = 'orig/FAST'
SC = pd.DataFrame(res)
print('S_TG = %.4f' % S_TG)
print(SC.round(3).to_string())
```