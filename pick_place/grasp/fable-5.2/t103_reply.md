HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers have not caught the carton when the hand reaches grasp height; the hand then keeps descending until the palm bumps the carton top (disturbing it) and lifts with open fingers, and the release also finishes ~13 steps late.

The seed 22 traces explain what triggers the lift. In training the hand stops descending at the step the fingers reach the carton width (49 mm at step 73, joint 1 velocity falling 0.16 to 0 while its command is still positive), so the grip catching the carton brakes the hand, and that stop starts the lift. In the target run the fingers are still at 64 mm at the same height, nothing brakes the hand, and it descends 16 mm further until the palm reaches the carton top (tilt 5 degrees). It reverses there 5 steps late with the fingers at 53 mm, which then close on a disturbed carton and squeeze it over. This means the reversal is not a fixed time: if the fingers arrive earlier the hand will stop earlier and higher, so what matters is where on the carton the fingers arrive. They must still be wider than the carton when the fingertips pass its top, and must reach its width while the grip site is at least about 1 cm below the top and no more than about 4 steps after the training reversal point. I will score the offsets against exactly this window (too early / good / too late) under the three gripper speeds.

```python
def arrival_scan(delta, kappa, s, beta=B_TG, gamma=G_TG, late_tol=4, depth_min=0.008):
    Wd = build(delta, kappa) if delta > 0 else W0d
    Ws, A7s, ARMs = replay(Wd, trD, eps_v, TMAX, s=s, beta=beta, gamma=gamma, w_floor=None)
    n = len(eps_v); karr = np.zeros(n); depth = np.zeros(n); clear = np.zeros(n)
    for i, e in enumerate(eps_v):
        trv = int(trev_v[i]); o = trD['obs'][e]
        dtop = o[:, 51] - (o[:, 9] + 0.08)
        above = np.where(dtop[:trv] > 0.012)[0]; tc = int(above[-1]) + 1 if len(above) else 0
        clear[i] = Ws[i, tc] - gw_v[i]
        hit = np.where(Ws[i, tc:trv+25] <= gw_v[i] + 1.0)[0]
        ta = tc + int(hit[0]) if len(hit) else trv + 25
        karr[i] = trv - ta
        depth[i] = -dtop[min(ta, trv)]          # site depth below carton top when the fingers arrive (hand stops there; capped at the training grasp depth)
    blocked = clear < 4.0                                   # fingers too narrow when passing the carton top
    early = (~blocked) & (depth < depth_min)
    late = (~blocked) & (karr < -late_tol)
    good = ~(blocked | early | late)
    return dict(delta=delta, s=round(s, 3), good=good.mean(), blocked=blocked.mean(), early_top_edge=early.mean(), late=late.mean(), karr_med=np.median(karr), karr_p10=np.quantile(karr, .1), karr_p90=np.quantile(karr, .9),
                depth_med_mm=np.median(depth)*1000, depth_p10_mm=np.quantile(depth, .1)*1000), good
res = []; goods = {}
for s_ in [0.050, S_TG, 0.071]:
    for dl in [0.0, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2]:
        r_, g_ = arrival_scan(dl, 2.0, s_); res.append(r_); goods[(dl, round(s_, 3))] = g_
r_, g_ = arrival_scan(0.0, 0.0, S_TR, beta=B_TR, gamma=G_TR); r_['delta'] = 'orig/FAST'; res.append(r_)
r_, g_ = arrival_scan(0.8, 2.0, S_TR, beta=B_TR, gamma=G_TR); r_['delta'] = '0.8/FAST'; res.append(r_)
AS = pd.DataFrame(res); print(AS.round(3).to_string())
print('training depth of site below carton top at reversal: median %.0f mm, p10 %.0f, p90 %.0f' % tuple(np.quantile([-(trD['obs'][e, int(trev_v[i]), 51] - (trD['obs'][e, int(trev_v[i]), 9] + 0.08))*1000 for i, e in enumerate(eps_v)], [.5, .1, .9])))
```