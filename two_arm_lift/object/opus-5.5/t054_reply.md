HYPOTHESIS: The target pot is ~20% larger (wall/rim 1.4 cm further out, 2.8 cm higher). The policy's training absolute approach path reaches rim height ~3 cm too far inward, so the inner finger (≈3.2 cm inward of the grip site along out) lands on the wall and never closes, and its absolute hold set-point leaves the bottom marginal.

Run 53 validates the target-geometry synthesis exactly for all 20 recorded seeds, so I can build target initial states for all 100 training seeds. The finger axis (hand y) is ~80% along the pot's out direction, so the inner fingertip sits ≈3.2 cm inward of the grip site. In training the grip site crosses below rim level (+2.5 cm above the bar) at out ≈ −1 to −3 cm, so that fingertip is 4-6 cm inward and clears the wall at −8.5 cm. Target crossing at ≈ −4.8 puts it on the wall.

Now I test the concept with an ideal perceived-translation transform inside the surrogate (exact IK joint shift) on the 100 target-geometry starts. I compare none, vertical-only and full (vertical + out), with metrics: out at crossing, the share with crossing out < −4 (jam risk), and the pose and grip action at t=40. If the full translation brings target crossing out back to the training values (−1/−3) and the t=40 pose to ≈(0, −2, −0.5), the canonicalization idea is confirmed.

```python
def ik_shift(q, r, d, iters=3):
    """joint config whose eef is translated by d (n,3) with same orientation"""
    p0, R0 = fk(q, r); tgt = p0 + d; qq = q.copy()
    for _ in range(iters):
        p, Rm = fk(qq, r); J = jac6(qq, r)
        dR = R0 @ np.transpose(Rm, (0,2,1)); w = 0.5*np.stack([dR[:,2,1]-dR[:,1,2], dR[:,0,2]-dR[:,2,0], dR[:,1,0]-dR[:,0,1]], -1)
        qq = qq + np.einsum('nij,nj->ni', np.linalg.pinv(J), np.concatenate([tgt-p, w], 1))
    return qq
def delta_r(O, r, kout=0.014, kz=0.028):
    h = O[:, sl('handle%d_xpos'%r)]; p = O[:, 0:3]; d = (h-p)[:, :2]; out = d/np.linalg.norm(d, axis=1, keepdims=True)
    return np.concatenate([kout*out, np.full((len(O),1), kz)], 1)
def perceive_ideal(O, kout=0.014, kz=0.028, kp=0.014):
    O = O.copy()
    for r in (0,1):
        D = delta_r(O, r, kout, kz)
        q = ik_shift(O[:, cs[r][0]], r, -D)
        O[:, cs[r][0]] = q; O[:, cs[r][1]] = np.cos(q); O[:, cs[r][2]] = np.sin(q)
        O[:, cs[r][3]] -= D; O[:, sl('handle%d_xpos'%r)] -= D
    O[:, 2] -= kp
    return O
_surr_core = surrogate
def surrogate_p(W, O0, T=45, perceive=None):
    # wrap: temporarily replace policy_act input
    global policy_act
    pa = policy_act
    if perceive is not None:
        policy_act = lambda W_, O_: pa(W_, perceive(O_))
    try:
        return _surr_core(W, O0, T=T)
    finally:
        policy_act = pa
def approach_metrics(TR, r, thr=0.025):
    R = np.stack([potframe(TR[:, t], r) for t in range(TR.shape[1])], 1)
    below = R[:, :, 2] < thr; first = np.where(below.any(1), below.argmax(1), -1)
    oc = np.array([R[e, first[e], 0] if first[e] >= 0 else np.nan for e in range(len(R))])
    return oc, first, R
O0_tg = to_target_geom(Otr[:, 0]); O0_tr = Otr[:, 0]
cases = [('TARGET none', O0_tg, None), ('TARGET vert', O0_tg, lambda O: perceive_ideal(O, kout=0.0)),
         ('TARGET full', O0_tg, perceive_ideal), ('TRAIN none', O0_tr, None), ('TRAIN full', O0_tr, perceive_ideal)]
SURR = {}
for name, O0, pf in cases:
    TR, AC = surrogate_p(Wo, O0, T=45, perceive=pf); SURR[name] = (TR, AC)
    s = name + ":"
    for r in (0,1):
        oc, first, R = approach_metrics(TR, r)
        s += f" | r{r} cross out med {np.nanmedian(oc)*100:5.2f} (q10 {np.nanpercentile(oc,10)*100:5.2f}) step {int(np.median(first[first>=0]))} jam(<-4) {np.mean((oc< -0.04)|np.isnan(oc)):.2f} t40 {np.round(np.median(R[:,40],0)*100,1)} grip40 {np.median(AC[:,40,8*r+7]):.2f}"
    print(s)
```