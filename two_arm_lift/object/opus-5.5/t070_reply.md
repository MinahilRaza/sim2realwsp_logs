HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). The policy's approach is a feedforward descend-and-retract pattern whose retract is too slow for a start that is 1.4 cm further from alignment and 2.8 cm lower relative to the bar. The fingers reach rim/bar-top level before straddling the bar and wedge; separately, the proprioceptive hold set-point leaves the bottom marginal.

Run 69 adds training-data evidence for the mechanism: the 11 training episodes where robot0 wedged started on average 1.8 cm further from alignment (rel_out −8.8 vs −7.0 cm), with the same height. So the policy is not robust to starts offset in exactly the direction the target imposes. It also shows there are no dead units (all std ≥ 0.40), so a gated controller would need to sacrifice active units, which is costly. I will look for a fix within the policy's own pathways instead. The retract is driven by the perceived outward error in g2h (gain 0.25-0.48), so an "anticipatory" extra perceived outward offset of the handle (linear in inputs via the pot-handle direction) should speed the retract. Meanwhile the canonical translation keeps the final equilibrium and the hold correct. I will test translation plus an extra perceived g2h-out offset of 1/2/3 cm, alone and with milder shoulder scaling, using a combined "clean approach" metric:
- crossing below 2 cm above the bar happens with out > −2.5 cm,
- the grasp zone (|out| < 2.5, rel_up < 1.5 cm) is reached within 60 steps.

```python
def perceive_combo(kout=0.014, kz=0.028, kp=0.014, g2h_out=0.0):
    def f(O):
        O = perceive_ideal(O, kout=kout, kz=kz, kp=kp)
        if g2h_out:
            for r in (0,1):
                h = O[:, sl('handle%d_xpos'%r)]; p = O[:, 0:3]; d = (h-p)[:, :2]; out = d/np.linalg.norm(d, axis=1, keepdims=True)
                O[:, sl('gripper%d_to_handle%d'%(r,r))][:, :2] += 0 # placeholder (slices return copies)
                gs = sl('gripper%d_to_handle%d'%(r,r)); O[:, gs.start:gs.start+2] += g2h_out*out
        return O
    return f
def clean_metric(TR, r, T=60):
    oc_, first, R = approach_metrics(TR, r, thr=0.02)
    crossok = oc_ > -0.025
    zone = (np.abs(R[:, :T+1, 0]) < 0.025) & (R[:, :T+1, 2] < 0.015) & (np.abs(R[:, :T+1, 1]) < 0.05)
    reached = zone.any(1); tz = np.where(reached, zone.argmax(1), -1)
    return crossok & reached, crossok, reached, tz
def summarize3(name, TR):
    s = f"{name:34s}"; both = np.ones(len(TR), bool)
    for r in (0,1):
        cl, co, re, tz = clean_metric(TR, r); both &= cl
        s += f"| r{r} clean {cl.mean():.2f} (cross-ok {co.mean():.2f}, zone {re.mean():.2f} @t{int(np.median(tz[tz>=0])) if (tz>=0).any() else -1}) "
    print(s + f"| BOTH clean {both.mean():.2f}")
    return both
for nm, W, pk in [('orig', Wo, None), ('transl', Wo, dict()), ('transl+g2h1', Wo, dict(g2h_out=0.01)), ('transl+g2h2', Wo, dict(g2h_out=0.02)),
                  ('transl+g2h3', Wo, dict(g2h_out=0.03)), ('transl+g2h2 + j2x0.5', W_scale_rows(Wo,[1,9],0.5), dict(g2h_out=0.02))]:
    for gnm, O0 in [('TGT', O0_tg), ('TRAIN', O0_tr)]:
        TR, AC = surrogate_t(W, O0, T=61, perceive=perceive_combo(**pk) if pk is not None else None)
        summarize3(f"{nm} {gnm}", TR)
```