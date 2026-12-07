HYPOTHESIS: The 1.2x larger target pot puts its handles 2.8 cm higher relative to both the table and the pot bottom, but the policy works with absolute heights learned for the training pot. Its feedforward approach drives the fingers onto the higher bar or rim (the main failure), and its hold regulation keeps the arms at the trained absolute height, leaving the pot bottom about 2.8 cm lower, near the 10 cm success line.

Run 61 showed the hold height is regulated almost entirely through the arm's own joint configuration (q, cos q, sin q): perceiving the arm 2 cm higher gives -0.005 to -0.006 commanded z. Pot and handle heights contribute almost nothing. So a perceived joint-configuration shift of 2.8 cm, gated by the pot-size cue, is a principled way to restore the hold set point. It is exact for q and approximately linear for cos/sin. It will not fix the approach, which the model showed is insensitive to perceived configuration.

For the approach, the candidate is an upward output bias. It delays the descent while horizontal feedback continues, and it would also raise the hold set point (about +1 cm of hold height per 0.15 of bias). Before choosing a combination, I'll sweep the bias more widely in the model. I'll report height at bar crossing, landing/clean rates, the "hover" rate (never descending below 1 cm above the bar within 60 steps), and height at step 40, for both environments. That tells me whether a bias big enough for the approach risks hovering.

```python
def approach_metrics(P):
    out={}
    for r in (0,1):
        zo=[]; hov=[]; z40=[]
        for p in P[r]:
            i = np.where(p[:,1] > -0.02)[0]
            zo.append(p[i[0],2] if len(i) else np.nan)
            hov.append(not (p[:,2] < 0.01).any()); z40.append(p[40,2])
        L = land_metric(P[r])
        out[r] = (np.nanmean(zo), np.mean(np.isnan(zo)), np.mean(L=='clean'), np.mean(hov), np.mean(z40))
    return out
print('format per robot: z_over_bar, frac never over, clean, hover(never<1cm), z@40')
for amp in [0.0, 0.3, 0.45, 0.6, 0.8, 1.0]:
    for nm,D,eps in [('TRAIN',tr,range(30)),('TARGET',tg,range(20))]:
        _,P = eval_model(Wc, D, eps, T=61, amp=amp) if amp else eval_model(Wc, D, eps, T=61)
        m = approach_metrics(P)
        print(f'bias {amp:.2f} {nm:6s}', ' | '.join(f'r{r}: {m[r][0]:+.3f} {m[r][1]:.2f} {m[r][2]:.2f} {m[r][3]:.2f} {m[r][4]:+.3f}' for r in (0,1)))
```