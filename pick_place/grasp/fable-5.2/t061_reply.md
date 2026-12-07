HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper (late for far cartons, throttled by the width regulator for the others), so at the arm reversal the fingers are still well above carton width, the lifting hand tips the carton, and the release is late for the same reason.

The training data show that approaching with partly closed fingers is normal and harmless: one finger first touches the carton at a median opening of 58 mm, in 25% of episodes this happens 7 or more steps before the reversal, and 22 of those 24 episodes succeed; episodes with 60-66 mm at 15 steps before reversal succeed 13 of 13 times. The two target episodes where closing began about 20 steps before the reversal (seeds 4, 17) tilted the carton 15-18 degrees but still held it, so very early closing is tolerated but not ideal. That gives a concrete goal for the slow gripper: about 60 mm at 7-10 steps before the reversal and grasp width at the reversal, i.e. continuous closing from about 17 steps before. I will now compare, in the replay, idealised versions of two mechanisms before writing any weights: a constant offset of the closing drive (the regulator keeps tracking a lower set point) and the same with the width feedback weakened (closing continues once started). I report the opening at 20, 15, 10, 5 and 0 steps before the reversal by carton position against that goal.

```python
def replay_hook(dd, eps, T, fn, s=S_TG, beta=B_TG, gamma=G_TG, w_floor=None, floor_from=None):
    n = len(eps); obs = dd['obs'][eps]
    w = dd['width'][eps, 0].copy(); ca = 1 - w/40.0; v = np.zeros(n)
    Wout = np.zeros((n, T+1)); Wout[:, 0] = w; A7 = np.zeros((n, T))
    for t in range(T):
        o = obs[:, t].copy(); o[:, 60] = w/2000.0; o[:, 61] = -w/2000.0; o[:, 62] = kv*v/2000.0; o[:, 63] = -kv*v/2000.0
        oo = obs[:, t].copy(); oo[:, 60] = 0.0399; oo[:, 61] = -0.0399; oo[:, 62:64] = 0.0
        a7 = fn(pre_out(W, o)[:, 7], pre_out(W, oo)[:, 7]); A7[:, t] = a7
        ca = np.clip(ca + s*np.sign(a7), -1, 1)
        v = beta*v + gamma*(40*(1 - ca) - w); wn = w + v
        hi = wn > 80.0; wn[hi] = 80.0; v[hi] = 0
        if w_floor is not None:
            lo = (wn < w_floor) & (t >= floor_from); v[lo] = (w_floor - w)[lo]; wn[lo] = w_floor[lo]
        wn = np.maximum(wn, 0.0)
        w = wn; Wout[:, t+1] = w
    return Wout, A7
idx = np.arange(len(eps_v))
def summarize(Ws, label):
    res = pd.DataFrame(dict(grp=grp_v, w20=Ws[idx, trev_v-20], w15=Ws[idx, trev_v-15], w10=Ws[idx, trev_v-10], w5=Ws[idx, trev_v-5], w0=Ws[idx, trev_v], gap0=Ws[idx, trev_v] - gw_v))
    # steps before reversal at which the opening first drops below 60 mm within the last 40 steps (first finger contact, typical) ; -5 if not by reversal+5
    kc = np.full(len(idx), -5.0)
    for i in idx:
        seg = Ws[i, trev_v[i]-40:trev_v[i]+6]; hit = np.where(seg < 60)[0]
        if len(hit): kc[i] = 40 - hit[0]
    res['k60'] = kc
    out = {}
    for g_ in ['near', 'mid', 'far', 'ALL']:
        r = res if g_ == 'ALL' else res[res.grp == g_]
        out[g_] = dict(w20=r.w20.median(), w15=r.w15.median(), w15_p10=r.w15.quantile(.1), w10=r.w10.median(), w5=r.w5.median(), w0=r.w0.median(), gap0=r.gap0.median(), gap0_p90=r.gap0.quantile(.9),
                       ok5=(r.gap0 <= 5).mean(), ok10=(r.gap0 <= 10).mean(), k60_med=r.k60.median(), k60_p90=r.k60.quantile(.9), k60_gt12=(r.k60 > 12).mean())
    print('--- ' + label); print(pd.DataFrame(out).T.round(2).to_string())
    return res
floor_from = (trev_v - 18)
# training reality (recorded openings, fast gripper)
Wrec = D['tr']['width'][eps_v][:, :TMAX+1]
_ = summarize(Wrec, 'TRAINING RECORDED (fast gripper): reference coordination')
for label, fn in [('slow gripper, original', lambda a, g: a),
                  ('slow, offset +0.6', lambda a, g: a + 0.6), ('slow, offset +1.0', lambda a, g: a + 1.0),
                  ('slow, width feedback x0.5, offset 0', lambda a, g: g + 0.5*(a - g)), ('slow, width feedback x0.5, offset +0.5', lambda a, g: g + 0.5*(a - g) + 0.5),
                  ('slow, width feedback x0.25, offset +0.5', lambda a, g: g + 0.25*(a - g) + 0.5), ('slow, width feedback x0.25, offset +0.8', lambda a, g: g + 0.25*(a - g) + 0.8)]:
    Ws, _ = replay_hook(D['tr'], eps_v, TMAX, fn, w_floor=gw_v, floor_from=floor_from)
    _ = summarize(Ws, label)
```