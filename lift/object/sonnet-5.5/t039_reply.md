HYPOTHESIS: the saved E1+E2 edit restores the training hold height by feeding forward the extra cube weight. I want to be sure the native gate (unit 125) stays on in the shaky target episodes, since those are the ones that need the compensation most.

The edit is saved (only b0, W2 column 125 and b2 changed). The gate is the weak point. Unit 125 was 0.89 on average in the target hold, but the mean fell to 0.58-0.78 at t_rel ≈ 30 in some episodes. So I'll check, per target episode, the gate in the lift and hold phases and the commanded lift it actually delivers, paying special attention to the failing and marginal episodes (1, 3, 10, 15) and the diagonal-grasp ones (0, 8, 10). If the gate is low where it matters, I'll build the gate from several native units instead.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def ep_gate_stats(e, units=(125,)):
    o=o_tg[e]; w=o[:,56]-o[:,57]; tc=40+np.argmax(w[40:]<0.07)
    if w[tc]>=0.07: return None
    h1 = policy_forward(Wo, o)[4]
    g = np.mean([(1+h1[:,u])/2 for u in units],axis=0)
    a0=policy_act(Wo,o); a1=policy_act(W_new,o)
    Js=np.array([jac(q) for q in o[:,10:17]])
    dz=np.einsum('nj,nj->n', Js[:,2,:], 0.05*(a1-a0)[:,:7])*1000
    sl_l=slice(tc+4,tc+25); sl_h=slice(tc+25,min(tc+250,499))
    return dict(ep=e, tc=tc, gate_lift=g[sl_l].mean(), gate_hold=g[sl_h].mean(), gate_min=g[tc+10:tc+250].min(), frac_below_half=(g[tc+10:tc+250]<0.5).mean(), dz_hold=dz[sl_h].mean(), width=w[sl_h].mean(), lifted=s_tg[e].mean(), succ=bool(tg['success'][e]))
rows=[ep_gate_stats(e) for e in range(20)]
rows=[r for r in rows if r]
import pandas as pd
G=pd.DataFrame(rows); print(G.round(3).to_string(index=False))
print('mean over eps: gate_hold %.3f  dz_hold %.2f mm/step'%(G.gate_hold.mean(), G.dz_hold.mean()))
# same for multi-unit gates
for units in [(125,191),(125,191,13),(125,168,13,191)]:
    gs=[]
    for e in range(20):
        r=ep_gate_stats(e,units)
        if r: gs.append((r['gate_hold'],r['gate_min'],r['frac_below_half']))
    gs=np.array(gs); print(units,'mean gate_hold %.3f, mean gate_min %.3f, mean frac<0.5 %.3f'%tuple(gs.mean(0)))
print('single 125: mean gate_min %.3f, mean frac<0.5 %.3f'%(G.gate_min.mean(), G.frac_below_half.mean()))
```