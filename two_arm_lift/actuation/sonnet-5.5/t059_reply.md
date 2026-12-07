HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on joints 0–3 and 5, while wrist joints 4 and 6 lose less. This nearly doubles the low‑frequency gain from action to joint speed. Saturated reach commands overshoot the handle, and the slow joint‑1 loop in the hold oscillates and drops the pot.

Folding the 15 repurposed units to their means has a measurable side effect on every output:
- **Robot1 arm:** mean |Δa| 0.037, with 10 % of training steps above 0.1.
- **Grippers:** about 0.03.

For scale, the policy's own step‑to‑step action change is about 0.55. The selected units were already the cheapest (0.006–0.010 each, against a median of 0.015), so better unit choice cannot reduce this. Only using fewer units can.

The wrist joints 4 and 6 are the natural candidates to drop. Their damping loss is smaller, and the uniform −1.93 over‑compensates them. Dropping their two linear relays would free 2 layer‑0 and 2 layer‑1 units, cutting the side effect by about a quarter. I will compare full G1 with G1 without wrist damping (wrist rows at s = 1 or s = 0.9) on:
- the reach model in both environments;
- the per‑joint one‑step error;
- the side effect on robot1 of mean‑replacing only 11 units.

If the reach and one‑step results stay essentially unchanged while robot1's perturbation drops, the smaller design is better.

```python
def gact_sub(o, damp, s_nd, K=12.0):
    z=zfun(Worig,o); a=np.clip(z,-1,1); v=o[:,40:47]; sv=sG1.copy(); cv=np.zeros(7)
    for j in range(7):
        if j in damp: cv[j]=-1.93
        else: sv[j]=s_nd
    f=cv*v; f[:,1]+=lim(v[:,1],0.154,K); a[:,0:7]=np.clip(sv*z[:,0:7]+f,-1,1); return a
for name, fn in [('G1 full', lambda o: gact(o,sG1,cG1,[1],V0c)), ('no wrist damp s=1', lambda o: gact_sub(o,[0,1,2,3,5],1.0)), ('no wrist damp s=.9', lambda o: gact_sub(o,[0,1,2,3,5],0.9))]:
    SOt,_ = sim_pj(fn, O0_all, ZTG0, ZR1); metrics3(SOt, 'TG '+name)
    SOr,_ = sim_pj(fn, O0_all, ZTR0, ZR1); metrics3(SOr, 'TR '+name)
    ac_ = fn(Otr); vc_ = Etg_pj[1,1]*v+Etg_pj[1,2]*0.05*ac_[:,0:7]; E_ = np.abs(vc_-vi)
    for k_, m in ph.items(): print('    %-11s per-joint 1step' % k_, (E_[m].mean(0)*1000).round(1), 'mean %.2f' % (E_[m].mean()*1000))
# side effect of mean-replacing only 11 units (drop wrist relays: sel0 order corresponds to joints 0..6 then governor)
sel0_11 = [sel0[j] for j in [0,1,2,3,5]] + [sel0[7]]; sel1_11 = [sel1[j] for j in [0,1,2,3,5]]
print('sel0 joint map', [(j, int(sel0[j])) for j in range(7)], 'gov', int(sel0[7]))
Wmr11 = mean_replace(Worig, sel0_11, sel1_11)
dA11 = act_delta(Wmr11, Worig, Otr); dA11g = act_delta(Wmr11, Worig, Otg_)
for nm, sl in groups.items():
    print('11 units %-8s train mean|da| %.4f frac>0.1 %.3f | target %.4f %.3f' % (nm, np.abs(dA11[:,sl]).mean(), (np.abs(dA11[:,sl])>0.1).mean(), np.abs(dA11g[:,sl]).mean(), (np.abs(dA11g[:,sl])>0.1).mean()))
```