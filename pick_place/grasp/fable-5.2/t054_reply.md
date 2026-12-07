HYPOTHESIS: The target gripper actuates about 3.1x slower (fitted command integrator step 0.059 instead of 0.183, plus an actuator lag of about 2 steps); the policy's width regulator and close command are timed for the fast gripper, so at the arm reversal the fingers are still well above carton width, the lifting hand tips the carton, and the release is late for the same reason.

The gripper model now fits the target finger motion to 0.93 mm RMS (median worst-case 1.4 mm per episode) with an integrator step of 0.059, against 0.183 in training, a ratio of 3.1. That is accurate enough to predict finger openings under candidate gripper readouts, because the differences that matter are 10-25 mm. Before building the closed-loop replay I need to know what the regulator's feed-forward term depends on, since that decides which edit advances it robustly. I will compute, for every training approach step, the gripper pre-activation the policy would produce with the fingers fully open and at rest, and tabulate it against the hand's height over the carton, steps to reversal, lateral offsets and carton position. If this "closing drive" is mainly a function of height above the carton, the anticipation can be expressed as acting at a larger height; if it varies strongly with carton position, the edit must equalise that as well.

```python
def open_drive(dd, e, ts):
    oc = dd['obs'][e, ts].copy()
    oc[:, 60] = 0.0399; oc[:, 61] = -0.0399; oc[:, 62:64] = 0.0
    return pre_out(W, oc)
rows = []
for _, r in ls_tr.iterrows():
    if r.t_rev < 50: continue
    e = int(r.ep); o = D['tr']['obs'][e]
    ts = np.arange(int(r.t_rev) - 45, int(r.t_rev) + 1)
    p = open_drive(D['tr'], e, ts)
    zbot = o[int(r.t_rev)-2:int(r.t_rev)+3, 51].min()
    for i, t in enumerate(ts):
        rows.append(dict(seed=int(r.seed), k=int(r.t_rev) - t, g=p[i, 7], rz=1000*o[t, 2], rx=1000*o[t, 0], ry=1000*o[t, 1],
                         dz=1000*(o[t, 51] - zbot), mx=o[0, 7], my=o[0, 8], w=D['tr']['width'][e, t], eefz=1000*o[t, 51]))
G = pd.DataFrame(rows)
def q(x): return pd.Series({'p10': x.quantile(.1), 'p25': x.quantile(.25), 'med': x.median(), 'p75': x.quantile(.75), 'p90': x.quantile(.9)})
print('closing drive g (a7 with fingers open and at rest) vs steps before reversal k:')
print(G.groupby('k').g.apply(q).unstack().iloc[::2].T.round(2).to_string())
G['rzb'] = pd.cut(G.rz, [0, 40, 45, 50, 55, 60, 65, 70, 80, 90, 100, 120, 300])
print('\ng vs height of grip site over carton centre rz (mm):'); print(G.groupby('rzb', observed=True).g.apply(q).unstack().T.round(2).to_string())
G['xg'] = pd.cut(G.mx, [-1, 0.06, 0.146, 1], labels=['near', 'mid', 'far'])
print('\nmedian g by carton x group and k:'); print(G.pivot_table(index='xg', columns='k', values='g', aggfunc='median', observed=True).iloc[:, ::3].round(2).to_string())
print('\nmedian rz by carton x group and k:'); print(G.pivot_table(index='xg', columns='k', values='rz', aggfunc='median', observed=True).iloc[:, ::3].round(0).to_string())
from numpy.linalg import lstsq
X = np.c_[np.ones(len(G)), G.rz, G.rx, G.ry, G.mx*1000, G.my*1000, G.k]
for cols, nm in [([0, 1], 'rz'), ([0, 6], 'k'), ([0, 1, 4, 5], 'rz+mx+my'), ([0, 1, 2, 3, 4, 5], 'rz,rx,ry,mx,my'), ([0, 6, 4, 5], 'k+mx+my')]:
    sel = G.k >= 3
    c, *_ = lstsq(X[sel][:, cols], G.g[sel].values, rcond=None)
    res = G.g[sel].values - X[sel][:, cols] @ c
    print('descriptive fit of g on %-16s R2=%.2f coefs=%s' % (nm, 1 - res.var()/G.g[sel].var(), np.round(c, 4)))
```