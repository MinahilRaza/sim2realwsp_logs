HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper (late for far cartons, throttled by the width regulator for the others), so at the arm reversal the fingers are still well above carton width, the lifting hand tips the carton, and the release is late for the same reason.

The decomposition shows no sparse structure: about 40 h1 units share 91% of the ramp of the closing drive, and the far-versus-near difference (-0.7 to -1.15) is spread over many units of both signs (largest single unit 56 with -0.25). So unit-by-unit surgery is not a sensible route; the edit has to be an offset or a direction in the gripper readout, with the regulator left to do the tracking. The open question for any "close earlier" edit is how narrow the fingers may be while the fingertips are still passing the carton top. I will answer that empirically from the recorded data: for each episode, the opening 20, 15 and 10 steps before the reversal, and whether the carton was disturbed (tilted or moved) before the fingers were supposed to touch it, and whether the grasp then held. If the episodes that were already at 55-65 mm at that stage show no more early disturbance or failure than the fully open ones, a 10-20 mm lower set point is safe.

```python
def tilt_deg(o):
    qv = o[..., 10:14]; return np.degrees(2*np.arcsin(np.clip(np.sqrt(qv[..., 0]**2 + qv[..., 1]**2), 0, 1)))
rows = []
for nm, dd, ls in [('train', D['tr'], ls_tr), ('target', D['tg'], ls_tg)]:
    for _, r in ls.iterrows():
        if r.t_rev < 50: continue
        e = int(r.ep); o = dd['obs'][e]; w = dd['width'][e]; t = int(r.t_rev)
        tl = tilt_deg(o); p0 = o[0, 7:10]
        disp = 1000*np.linalg.norm(o[:, 7:9] - p0[:2], axis=1)
        # first disturbance: tilt > 1 deg or horizontal displacement > 2 mm
        dis = np.where((tl[:t+10] > 1.0) | (disp[:t+10] > 2.0))[0]
        k_dis = t - dis[0] if len(dis) else -99
        rows.append(dict(env=nm, seed=int(r.seed), succ=r.succ, held=r.held, mx=r.mx, w20=w[t-20], w15=w[t-15], w10=w[t-10], w5=w[t-5], w0=w[t],
                         k_dis=k_dis, w_at_dis=w[t-k_dis] if k_dis > -99 else np.nan, ry15=1000*abs(o[t-15, 1]), ry5=1000*abs(o[t-5, 1]), tilt_rev=tl[t], tiltmax=tl[t:t+25].max()))
Cn = pd.DataFrame(rows)
T_ = Cn[Cn.env == 'train']
print('TRAIN: first carton disturbance, steps before reversal (k_dis): quantiles', T_.k_dis.quantile([.1, .25, .5, .75, .9]).tolist())
T_ = T_.assign(w15b=pd.cut(T_.w15, [0, 60, 66, 72, 78, 81]))
print(T_.groupby('w15b', observed=True).agg(n=('succ', 'size'), succ=('succ', 'mean'), held=('held', 'mean'), k_dis_med=('k_dis', 'median'), k_dis_p90=('k_dis', lambda x: x.quantile(.9)),
                                             early_dis=('k_dis', lambda x: (x >= 7).mean()), w_at_dis=('w_at_dis', 'median'), ry15=('ry15', 'median'), tilt_rev=('tilt_rev', 'median')).round(2).to_string())
T_ = T_.assign(w10b=pd.cut(T_.w10, [0, 55, 62, 70, 78, 81]))
print(T_.groupby('w10b', observed=True).agg(n=('succ', 'size'), succ=('succ', 'mean'), held=('held', 'mean'), k_dis_med=('k_dis', 'median'), early_dis=('k_dis', lambda x: (x >= 7).mean()), w_at_dis=('w_at_dis', 'median')).round(2).to_string())
print('\nTRAIN episodes with early disturbance (k_dis >= 7):'); print(T_[T_.k_dis >= 7][['seed', 'succ', 'held', 'mx', 'w20', 'w15', 'w10', 'w5', 'w0', 'k_dis', 'w_at_dis', 'ry15']].round(1).to_string())
print('\nTARGET:'); print(Cn[Cn.env == 'target'][['seed', 'succ', 'held', 'mx', 'w20', 'w15', 'w10', 'w5', 'w0', 'k_dis', 'w_at_dis', 'ry15', 'ry5', 'tilt_rev', 'tiltmax']].round(1).to_string())
```