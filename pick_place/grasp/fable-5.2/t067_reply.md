HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton, and the release takes about 20 steps instead of 7, so the hand carries the carton 3-7 cm further toward the far edge of the compartment before it drops.

There are 18 units that switch sign between early hold and the open command, with median switch times 8-17 steps before the command; together they already carry -2.8 of the -4.95 ramp of a7. Four of them (2, 76, 74, 180) sit in their early-hold state throughout the approach as well, so an extra gripper weight on them would act only once the carry is under way, switching on 13-17 steps before the usual open command. For the approach offset, the 13 clean phase units are candidates, but I must first check two things: exactly when they switch relative to the arm reversal, and whether their state depends on the fingers (if they switched as soon as the fingers start closing, the offset would cancel itself). I will measure their switch times relative to the reversal and run counterfactuals on approach states with the fingers set to partly closed and moving. If they switch at or after the reversal and ignore the finger state, they are a safe carrier for the approach offset.

```python
clean_units = [139, 130, 214, 52, 88, 237, 53, 129, 19, 102, 70, 58, 25]
s_app = np.sign(M.loc[clean_units, 'app'].values)
rows = []
for j, u in enumerate(clean_units):
    ft = []
    for _, r in ls_tr.iterrows():
        if r.t_rev < 50: continue
        e = int(r.ep); trv = int(r.t_rev); h = D['tr']['H1'][e, :, u]
        t = trv - 30
        while t < trv + 40 and np.sign(h[t]) == s_app[j]: t += 1
        ft.append(t - trv)
    ft = np.array(ft)
    rows.append(dict(unit=u, s_app=s_app[j], flip_med=np.median(ft), p10=np.quantile(ft, .1), p90=np.quantile(ft, .9), never=(ft >= 40).mean(), before_m5=(ft < -5).mean()))
print('clean phase units: first sign flip relative to the arm reversal (steps; negative = before)'); print(pd.DataFrame(rows).round(2).to_string(index=False))
# counterfactual: approach states (k = 12, 8, 5, 3) with fingers forced to 50 mm and closing at slow-gripper speed, or at fast speed
def cf(k, width_mm, fv):
    H = []
    for _, r in ls_tr.iterrows():
        if r.t_rev < 50: continue
        o = D['tr']['obs'][int(r.ep), int(r.t_rev) - k].copy()[None]
        if width_mm is not None:
            o[:, 60] = width_mm/2000.0; o[:, 61] = -width_mm/2000.0; o[:, 62] = fv; o[:, 63] = -fv
        H.append(h1_of(W, o)[0, clean_units])
    return np.array(H)
print('\nmean of s_app*h over the 13 units (1 = approach state, -1 = holding state) at approach states with counterfactual finger state:')
for k in [20, 12, 8, 5, 3, 1]:
    line = 'k=%2d ' % k
    for nm, wmm, fv in [('recorded', None, 0), ('open,rest', 79.8, 0.0), ('60mm,slow closing', 60, -0.02), ('48mm,slow closing', 48, -0.02), ('48mm,rest', 48, 0.0), ('60mm,fast closing', 60, -0.06)]:
        Hc = cf(k, wmm, fv); line += ' | %s: %.2f (min unit %.2f)' % (nm, (Hc*s_app).mean(), (Hc*s_app).mean(0).min())
    print(line)
# in target failed-grasp episodes: do the units return to the approach state?
print('\ntarget episodes: mean of s_app*h over the 13 units at t_rev-10, t_rev+10, t_rev+30, t_rev+60, t=300, t=499')
for _, r in ls_tg.iterrows():
    e = int(r.ep); trv = int(r.t_rev); H = D['tg']['H1'][e][:, clean_units]*s_app
    print(' seed %2d %s grasp_first=%4d: %s' % (r.seed, 'OK  ' if r.succ else 'FAIL', D['tg']['pf'][e, 1], np.round([H[min(t, 499)].mean() for t in (trv-10, trv+10, trv+30, trv+60, 300, 499)], 2)))
```