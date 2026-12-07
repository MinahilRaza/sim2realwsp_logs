HYPOTHESIS: The target pot is ~20% larger (bar/rim 2.8 cm higher and 1.4 cm further out relative to the robots). The policy's vertical motion is phase-driven: it descends at a feedforward rate until it closes the gripper, then lifts. It has almost no feedback on handle height (local gain dv_up/dg2h_z ≤ 0.1, and ~0.02 for robot1, even near the handle), so in the target it reaches bar/rim level before its outward motion has cleared the rim and bar, and it jams.

Run 57 confirms there is no vertical regulation pathway to amplify. The strong dependence of v_up on rel_up near the handle comes from the phase (closing → lifting), not from height feedback. Run 40 (scaling the descent) and run 54 (ideal perceived translation) show that neither slowing descent nor perceptual shifts fix the path, because outward motion is coupled to descending. So first I need to know what change in the commanded motion would produce a rim-clearing approach. I will test idealized action transforms in the free-space surrogate (exact Jacobian, Cartesian decomposition), all evaluated on 100 target-geometry starts, plus training:
- scaling the horizontal command (×1.5, ×2),
- scaling the out-only component,
- scaling vertical (×0.5),
- combinations, applied always or only when far (>3.5 cm).

The metric is crossing-out (needs ≳ −2 cm like training) and the pose/grip at t=40. This tells me which output pathway an edit must change, and how strongly.

```python
def make_act_transform(ch=1.0, cz=1.0, cout=None, far_only=False):
    def f(O, a):
        a = a.copy()
        for r in (0,1):
            q = O[:, cs[r][0]]; J = jac6(q, r); Jp = J[:, :3]
            u = a[:, 8*r:8*r+7]; v = np.einsum('nij,nj->ni', Jp, u)
            ax = potaxes(O, r)
            vloc = np.einsum('naj,nj->na', ax, v)
            s = np.ones_like(vloc); s[:, 0] = ch if cout is None else cout; s[:, 1] = ch; s[:, 2] = cz
            if far_only:
                R = potframe(O, r); far = (np.linalg.norm(R[:, :2], axis=1) > 0.035)
                s[~far] = 1.0
            vnew = np.einsum('naj,na->nj', ax, vloc*s)
            # minimal joint change achieving new Cartesian velocity, orientation part unchanged
            dv6 = np.concatenate([vnew - v, np.zeros_like(v)], 1)
            u2 = u + np.einsum('nij,nj->ni', np.linalg.pinv(J), dv6)
            a[:, 8*r:8*r+7] = np.clip(u2, -1, 1)
        return a
    return f
def surrogate_t(W, O0, T=45, act_tf=None, perceive=None):
    global policy_act
    pa = policy_act
    def new_pa(W_, O_):
        Oin = perceive(O_) if perceive is not None else O_
        a = np.clip(np.asarray(pa(W_, Oin)), -1, 1)
        return act_tf(O_, a) if act_tf is not None else a
    policy_act = new_pa
    try: return _surr_core(W, O0, T=T)
    finally: policy_act = pa
def summarize(name, TR, AC):
    s = f"{name:28s}"
    for r in (0,1):
        oc, first, R = approach_metrics(TR, r)
        s += f"| r{r} cross {np.nanmedian(oc)*100:5.1f} q25 {np.nanpercentile(oc,25)*100:5.1f} st {int(np.median(first[first>=0])) if (first>=0).any() else -1:2d} ok(>-2.5) {np.mean(oc > -0.025):.2f} t40 {np.round(np.median(R[:,40],0)*100,1)} g40 {np.median(AC[:,40,8*r+7]):5.2f} "
    print(s)
tests = [('none', {}), ('ch1.5', dict(ch=1.5)), ('ch2', dict(ch=2.0)), ('cout2', dict(cout=2.0)), ('cz0.5', dict(cz=0.5)),
         ('ch2 cz0.5', dict(ch=2.0, cz=0.5)), ('ch2 far', dict(ch=2.0, far_only=True)), ('cout2 cz0.5 far', dict(cout=2.0, cz=0.5, far_only=True))]
for nm, kw in tests:
    TR, AC = surrogate_t(Wo, O0_tg, T=45, act_tf=make_act_transform(**kw) if kw else None)
    summarize('TGT '+nm, TR, AC)
TR, AC = surrogate_t(Wo, O0_tr, T=45); summarize('TRAIN none', TR, AC)
TR, AC = surrogate_t(Wo, O0_tr, T=45, act_tf=make_act_transform(ch=2.0)); summarize('TRAIN ch2', TR, AC)
```