HYPOTHESIS: The weaker target fingers are pinned by the lever whenever the policy pushes forward along the approach (z ≤ about -3 mm) and laterally (≥ about +30 mm). The policy gives that push whenever finger 2 reads "open", because finger 2 is its only aperture signal. That causes deep jams. In hold, the one-sided grip reads as "closed", which lowers the pull.

The lateral-push relation survives without ep5 (lat > 30: median 0.03 mm/step; +10..+30: about 1.0-1.2). Within lateral bins, though, the z push is the stronger predictor in the target. z ≤ -3 stalls finger 1 at every lateral level (0.04-0.46 mm/step), while z > -3 lets it open (1.45-2.46). In training, finger 1 opens in all bins. This explains why C (lateral only) is weak on its own and why A1 works: A1 also turns the z push from about -13 to about 0. The open question is closed-loop. As finger 1 reopens under A1, its reading rises and z may turn negative again, so finger 1 could settle at a partial opening (about 25 mm in ep5) rather than fully opening. I will build a descriptive data model of the target finger-1 opening rate as a function of (lat, z) push, using k-nearest neighbours on the 441 recorded target states. Then I will run a quasi-static loop on recorded jam states. Finger 1 starts at its recorded stall value; each step the policy's push is recomputed with the updated finger-1 reading, the model supplies dq1, and the loop runs for up to 150 steps. Each candidate (orig, A1, A1+C0.7, alpha = 0.5) gets an equilibrium finger-1 opening. A candidate that drives finger 1 to ≥ 36 mm, the opening at which the recorded ep7/ep16 escapes let the lever in, should resolve deep jams. One that stalls near 25 mm likely will not.

```python
from sklearn.neighbors import KNeighborsRegressor
Xm = d_tg[['lat','z']].values; ym = d_tg['dq1'].values
knn = KNeighborsRegressor(n_neighbors=15, weights='distance').fit(Xm / np.array([10.0, 5.0]), ym)
def rate_model(lat, z): return knn.predict(np.c_[lat/10.0, z/5.0])
# sanity: model on grid
for zz in [-12, -6, -2, 4]:
    print(f'model dq1 at z={zz:+d}:', ' '.join(f'lat{L:+d}:{rate_model(np.array([L]),np.array([zz]))[0]:.2f}' for L in [0, 15, 25, 35, 40]))
def quasi_static(state, Wd, steps=150):
    s = state.copy(); q1v = s[60]; hist = []
    for k in range(steps):
        s[60] = q1v
        c = cmd_local_batch(s[None], act(s[None], Wd))[0]
        dq = max(0.0, rate_model(np.array([c[1]]), np.array([c[2]]))[0]) / 1000.0
        q1v = min(0.040, q1v + dq); hist.append((q1v, c[1], c[2]))
    return np.array(hist)
cands = {'orig': Wor, 'A1': W_A1, 'A1+C0.7': W_A1C, 'a0.5': W_a[0.5], 'C0.7': W_C}
jam_pts = [(5, 100), (5, 200), (7, 60), (16, 44), (6, None), (9, 120)]
for e, t in jam_pts:
    if t is None:
        ts_ = np.where((Otg[e,:300,60] < 0.025) & (Otg[e,:300,61] < -0.03))[0]; t = int(ts_[len(ts_)//2])
    out = []
    for nm_, Wd_ in cands.items():
        h_ = quasi_static(Otg[e, t], Wd_)
        out.append(f'{nm_}: q1 {1000*h_[-1,0]:4.1f}mm (lat {h_[-1,1]:+.0f}, z {h_[-1,2]:+.0f})')
    print(f'ep{e} t{t} start q1 {1000*Otg[e,t,60]:.1f}, q2 {1000*Otg[e,t,61]:.1f} ->', ' | '.join(out))
```