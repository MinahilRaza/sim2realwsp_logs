HYPOTHESIS: The target gripper actuates ~3.3x slower (finger command integrator step 0.06 instead of 0.2), so the arm reverses into the lift about 5 steps after the close command while the fingers are still 10-30 mm short of the carton; the moving, half-closed fingers then push the carton over, and at release the late opening carries the carton past its compartment.

Even the pre-closed target failures (seeds 14, 10, 22, opening 53-60 mm at the final close) follow the same pattern: the pads would only touch at about 40-45 mm (training grasp openings are 37-55 mm, median 43), the fingers need 5-8 more steps to get there at 2.4 mm/step, and by then the hand has risen 10-30 mm and drifted sideways, tilting the carton. So pre-closing to 56 mm is not enough by itself; the pads must be at carton width when the arm reverses. I now want a clean per-episode statistic: the opening at the moment the arm reverses (a1 pre-activation crossing below -1) against the final grasp opening, for target successes, target failures and training. If the hypothesis is right, the gap "opening at arm reversal minus eventual grasp opening" should separate target successes from failures and be small in training.

```python
def lift_stats(d, ev):
    rows = []
    for _, r in ev.iterrows():
        e = int(r.ep); o = d['obs'][e]
        _, _, _, _, h1, out = fwd(W, o)
        pre = h1 @ W['W2'].T + W['b2']
        width = 1000*(o[:, 60] - o[:, 61])
        q = o[:, 10:14]; tilt = np.degrees(2*np.arcsin(np.clip(np.sqrt(q[:, 0]**2 + q[:, 1]**2), 0, 1)))
        # final close: last sign change of a7 from <=0 to >0 before the arm reversal
        tf = -1
        for t in range(20, 300):
            if pre[t, 1] < -1 and (pre[t:t+3, 1] < 0).all() and o[t, 51] < 0.96:
                tf = t; break
        tcl = -1
        if tf > 0:
            t = tf
            while t > 0 and pre[t, 7] > 0: t -= 1
            tcl = t + 1
        g = d['phases'][e, :, 1]
        gw = np.nan
        if g.any():
            gs = np.where(g)[0]; gw = np.median(width[gs[:10]])
        rows.append(dict(seed=int(r.seed), succ=r.succ, mx=round(float(r.mx), 2), t_close=tcl, t_rev=tf, lead=tf - tcl,
                         w_close=width[tcl] if tcl >= 0 else np.nan, w_rev=width[tf] if tf >= 0 else np.nan,
                         w_rev4=width[tf+4] if tf >= 0 else np.nan, grasp_w=gw,
                         first_grasp=int(d['phase_first_step'][e, 1]), tiltmax=tilt[tf:tf+25].max() if tf >= 0 else np.nan,
                         held=bool(g[tf+8:tf+20].mean() > 0.5) if tf >= 0 else False))
    return pd.DataFrame(rows)
ls_tg = lift_stats(tg, ev_tg); ls_tr = lift_stats(tr, ev_tr)
print('TARGET'); print(ls_tg.round(1).to_string())
print('\nTRAIN summary'); print(ls_tr[['lead','w_close','w_rev','w_rev4','grasp_w','tiltmax']].describe().round(1).to_string())
print('train held rate', ls_tr.held.mean(), ' target held rate', ls_tg.held.mean())
print('\ntrain: opening at arm reversal minus grasp opening:', (ls_tr.w_rev - ls_tr.grasp_w).describe().round(1).to_dict())
print('target successes:', (ls_tg.w_rev - ls_tg.grasp_w)[ls_tg.succ].round(1).tolist())
print('target w_rev by held:', ls_tg.groupby('held').w_rev.describe().round(1).to_string())
```