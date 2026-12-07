HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

WG3 (units re-selected by approach and hold effect) matches the ideal gate exactly as WG2 does. Its approach-phase side effect is slightly lower (0.078 versus 0.084 rms) and its hold-phase side effect slightly higher (0.065 versus 0.059). In the surrogate it is marginally better (target P(no wedge, both arms) 0.734 versus 0.728; training 0.840 versus 0.837; robot0 grasp-zone reach 0.82 versus 0.75). The built gate is essentially never on in target grasped states, and on in 1.9% of training robot0 grasped states (the lifted, tilted cases).

To choose between them I'll compare their hold-phase up commands, since the hold matters as much as the approach. To check robustness I'll vary each gate parameter in the ideal surrogate: radius 12.5/13.5 cm, upper band edge 3.0/4.0 cm, lower edge 0.8/1.6 cm and shoulder strength 2/4. A fix that only works at one exact parameter setting would be fragile; I expect the gain over E1 alone (0.618) to persist across all variations.

```python
for nm_, Oarr, D in [('TRAIN hold', Otr, tr), ('TARGET hold', Otg, tg)]:
    Oh_ = hold_states(Oarr, D)
    print(f"{nm_}: up mm/step E1 {np.round(up_cmd(WV, Oh_).mean(0),2)} WG2 {np.round(up_cmd(WG2, Oh_).mean(0),2)} WG3 {np.round(up_cmd(WG3, Oh_).mean(0),2)}")
sens = {'rho .125': dict(rho=0.125), 'rho .135': dict(rho=0.135), 'zc .030': dict(zc=0.030), 'zc .040': dict(zc=0.040),
        'zlo .008': dict(zlo=0.008), 'zlo .016': dict(zlo=0.016), 'k2 2': dict(k2=2.0), 'k2 4': dict(k2=4.0)}
for nm_, kw_ in sens.items():
    gs_ = make_gate_band(use_open=False, **kw_)
    out_s = []
    for env_, O_ in [('TG', O0_tg), ('TR', O0_tr)]:
        TR_, AC_ = surrogate_pre(WV, O_, T=61, gate_spec=gs_)
        pb = np.ones(len(TR_)); zz = []
        for r in (0,1):
            p, w = wedge_prob(TR_, r); pb *= (1-p); cl, co, re, tz = clean_metric(TR_, r); zz.append(re.mean())
        out_s.append(f"{env_} P(no wedge both) {pb.mean():.3f} zone r0/r1 {zz[0]:.2f}/{zz[1]:.2f}")
    print(f"{nm_:9s} | " + ' | '.join(out_s))
```