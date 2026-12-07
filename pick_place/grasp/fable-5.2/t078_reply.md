HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton (or, for far cartons, the hand keeps pushing down until the fingers arrive and tilts it), and the release takes about 20 steps instead of 7, so the carton is carried 3-7 cm further before it drops.

The spread of the closing drive at a fixed stage of the approach is not explained by readable geometry (descriptive fits reach R² of only 0.2-0.5); the strongest single relation is with descent speed (correlation about -0.6), meaning the drive rises as the arm slows, which is not a usable early cue. So I cannot time the offset better by conditioning on the approach. What I can do is compress the spread through the finger opening itself: give a larger offset while the fingers are still wide open and let it fall to the base level once they are partly closed. Episodes whose drive stays flat (like seeds 0 and 18) then get pre-closed to the mid-60s, while episodes that already pre-close get no more than the base offset. My earlier shaped variants went the wrong way (they dropped the offset to zero when partly closed). I will test this corrected shape in the idealised replay on both training and target arm states against plain offsets, before looking for a width-reading signal in the network to implement it.

```python
def run_hook_set(dd, eps, trev, gw, fn, T):
    n = len(eps); obs = dd['obs'][eps]
    w = dd['width'][eps, 0].copy(); ca = 1 - w/40.0; v = np.zeros(n); Wout = np.zeros((n, T+1)); Wout[:, 0] = w
    for t in range(T):
        o = obs[:, t].copy(); o[:, 60] = w/2000.0; o[:, 61] = -w/2000.0; o[:, 62] = kv*v/2000.0; o[:, 63] = -kv*v/2000.0
        a7 = fn(pre_out(W, o)[:, 7], w, t < trev - 1)
        ca = np.clip(ca + S_TG*np.sign(a7), -1, 1)
        v = B_TG*v + G_TG*(40*(1 - ca) - w); wn = w + v
        hi = wn > 80.0; wn[hi] = 80.0; v[hi] = 0
        lo = (wn < gw) & (t >= trev - 18); v[lo] = (gw - w)[lo]; wn[lo] = gw[lo]
        w = np.maximum(wn, 0.0); Wout[:, t+1] = w
    return Wout
def metrics(Ws, trev, gw):
    n = len(trev); ii = np.arange(n); gap0 = Ws[ii, trev] - gw
    ka = np.full(n, -6.0); kc = np.full(n, -5.0)
    for i in ii:
        hit = np.where(Ws[i, trev[i]-18:trev[i]+6] <= gw[i] + 2)[0]
        if len(hit): ka[i] = 18 - hit[0]
        hit = np.where(Ws[i, trev[i]-40:trev[i]+6] < 60)[0]
        if len(hit): kc[i] = 40 - hit[0]
    return dict(w15=np.median(Ws[ii, trev-15]), w15_p10=np.quantile(Ws[ii, trev-15], .1), w10=np.median(Ws[ii, trev-10]), w5=np.median(Ws[ii, trev-5]), gap0=np.median(gap0), gap0_p90=np.quantile(gap0, .9),
                ok5=(gap0 <= 5).mean(), ok10=(gap0 <= 10).mean(), late=(ka < -3).mean(), early=(ka > 6).mean(), in_win=((ka >= -3) & (ka <= 6)).mean(), k60_gt12=(kc > 12).mean())
mg = ~np.isnan(gw_ref); eps_g2 = eps_g[mg]; trev_g2 = trev_g[mg]; gw_g2 = gw_ref[mg]
shapes = [('plain +0.6', lambda a, w, m: a + 0.6*m), ('plain +0.7', lambda a, w, m: a + 0.7*m), ('plain +0.8', lambda a, w, m: a + 0.8*m), ('plain +1.0', lambda a, w, m: a + 1.0*m),
          ('open 1.4 -> floor 0.6 (0.04/mm)', lambda a, w, m: a + np.maximum(1.4 - 0.04*(80 - w), 0.6)*m),
          ('open 1.6 -> floor 0.6 (0.04/mm)', lambda a, w, m: a + np.maximum(1.6 - 0.04*(80 - w), 0.6)*m),
          ('open 1.6 -> floor 0.6 (0.07/mm)', lambda a, w, m: a + np.maximum(1.6 - 0.07*(80 - w), 0.6)*m),
          ('open 2.0 -> floor 0.6 (0.07/mm)', lambda a, w, m: a + np.maximum(2.0 - 0.07*(80 - w), 0.6)*m),
          ('open 1.6 -> floor 0.5 (0.05/mm)', lambda a, w, m: a + np.maximum(1.6 - 0.05*(80 - w), 0.5)*m)]
rows = []
for nm, fn in shapes:
    rows.append(dict(shape=nm, states='train(84)', **metrics(run_hook_set(D['tr'], eps_v, trev_v, gw_v, fn, TMAX), trev_v, gw_v)))
    rows.append(dict(shape=nm, states='target(18)', **metrics(run_hook_set(D['tg'], eps_g2, trev_g2, gw_g2, fn, int(trev_g2.max()) + 7), trev_g2, gw_g2)))
print(pd.DataFrame(rows).sort_values(['states', 'shape']).round(2).to_string(index=False))
```