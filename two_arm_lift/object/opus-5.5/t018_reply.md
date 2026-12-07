HYPOTHESIS: The target pot's body is larger: handles sit 0.074 m instead of 0.060 m above the pot centre (+1.4 cm), the pot centre is +1.4 cm higher (so handles +2.8 cm), and handles are 1.4 cm further out. The policy's mostly absolute approach jams the open grippers on the handle loop, and its absolute hold height leaves the bottom marginal at 10 cm.

The size cue works. With a 0.060 m baseline, σ = mean(handle z) − pot z − 0.060 is ≈ 0 in training (median 0, 90% of lifted states within −2 mm, rare 33°-tilted states down to −10 mm). In target it is +14 mm on the table and +11…+14 mm when lifted. The rotation-invariant handle-separation cue is exactly 0 vs 14 mm, but it is nonlinear. Now I'll define the "ideal" (exact, nonlinear) translated perception. Each arm perceives its own handle and itself shifted by −Δ_r (Δz = 2σ, Δout = separation-based), with joints shifted through the 6-D Jacobian pseudo-inverse so orientation is unchanged, and the pot perceived σ lower. I'll roll it closed-loop on the free-space model from the 20 target start states, along with z-only and unedited variants. I'll compare the grip-site path relative to the handle in the pot frame against the recorded training paths of the same seeds. If the ideal variant reproduces the training relative approach (≈ out −2.8, up +3.5 cm at step 20, descending onto the bar) while the unedited one reproduces the recorded target jam path (out −5, up +2), the translation idea is confirmed in the regime the model can predict.

```python
def perceive(O, use_z=True, use_out=True, out_mode='exact'):
    O = O.copy()
    sig = (O[...,9]+O[...,12])/2 - O[...,2] - 0.06
    if not use_z: sig = sig*0
    p = O[..., 0:3].copy()
    for r in [0,1]:
        h = O[..., 7+3*r:10+3*r].copy()
        d = np.zeros(h.shape)
        d[...,2] = 2*sig
        if use_out:
            hp = h[..., :2]-p[..., :2]; n = np.linalg.norm(hp,axis=-1,keepdims=True)
            d[..., :2] = (n-0.155)*hp/n
        O[..., 7+3*r:10+3*r] = h - d
        O[..., 54+50*r:57+50*r] -= d
        qs = slice(19+50*r, 26+50*r); q = O[..., qs]
        qn = q + dq_for(q, fkp[r], -d)
        O[..., qs] = qn; O[..., 26+50*r:33+50*r]=np.cos(qn); O[..., 33+50*r:40+50*r]=np.sin(qn)
    O[..., 2] -= sig
    return O
def rollout_fn(actfn, o0, T):
    o = o0.copy(); traj=[o.copy()]; acts=[]
    for t in range(T):
        a = actfn(o); acts.append(a); o = model_step(o, a, None); traj.append(o.copy())
    return np.stack(traj,1), np.stack(acts,1)
variants = {'orig': lambda o: policy_act(Wo, o),
            'ideal z+out': lambda o: policy_act(Wo, perceive(o)),
            'ideal z only': lambda o: policy_act(Wo, perceive(o, use_out=False)),
            'ideal out only': lambda o: policy_act(Wo, perceive(o, use_z=False))}
res = {}
for k, fn in variants.items():
    res[k] = rollout_fn(fn, To[:,0], 30)
for r in [0,1]:
    print(f'robot{r}: eef - handle (out, lat, up) cm, median over 20 eps')
    ref = pot_frame(Ro, r)[:, :31]*100
    rec = pot_frame(To, r)[:, :31]*100
    for s in [10,15,20,25,30]:
        line = f' s{s} TRAIN rec {np.median(ref[:,s],0).round(1)}  TG rec {np.median(rec[:,s],0).round(1)}'
        for k in res: line += f' | {k} {np.median(pot_frame(res[k][0], r)[:, s]*100,0).round(1)}'
        print(line)
```