HYPOTHESIS: robot0's joint damping is halved in the target environment. The ideal compensation clip(s·clip(pre) − K·v) would almost perfectly restore the training motion (one-step velocity mismatch on target states 0.0021 rad/s, vs 0.0202 uncorrected). A network implementation is limited to clip(s·pre − K·v) (0.0115), because the policy's output clip comes after any correction.

The comparison is informative. The idealised exact emulation V2 removes about 90% of the motion error; V1, the best any additive in-network correction can do, removes about 43%. The network edit A reaches 0.0132, so freezing 14 units costs only about 0.0017 more than V1 (freeze-only mean |ΔA| 0.04–0.05). The main limitation is therefore saturated commands: when the policy outputs a pre-clip value well above 1, the arm in the target accelerates to up to twice the training speed, and no additive term can take effect until it outweighs the excess. Before designing around this, I will check where it matters. I will compute V1 vs V2 per phase window, and for robot0's saturated joint-steps the steady speed the closed loop would settle at, both under training and under candidate A. For the latter I use the policy's own velocity feedback, measured as the actual pre-clip change when v is set to the training steady speed. A V1 ≈ V2 gap concentrated in the first 20 steps (initial swing) and small in grasp/hold would mean A largely fixes the phases where failures occur. A large gap in grasp/hold would mean I need an approach that also limits saturated speed.

```python
def per_phase_virtual(d, s=0.87, K=2.0):
    o = d['obs'].reshape(-1,119); E_=d['obs'].shape[0]; pre = preclip(W, o)[:, 0:7]; v = o[:, 40:47]
    a_orig = np.clip(pre,-1,1); v_star = TR[2]*0.05*a_orig + TR[3]*v
    t = np.tile(np.arange(500), E_)
    res = {}
    for lab_, a_new in [('unf', a_orig), ('V1', np.clip(s*pre - K*v, -1, 1)), ('V2', np.clip(s*a_orig - K*v, -1, 1)), ('A', act(A, o)[:, 0:7])]:
        e2 = ((TG[2]*0.05*a_new + TG[3]*v - v_star)**2).mean(1)
        res[lab_] = [round(float(np.sqrt(e2[m].mean())),4) for m in [t<20, (t>=20)&(t<60), (t>=60)&(t<150), t>=150]]
    return res
for name,d in [('train',tr),('target',tg)]:
    print(name, 'rms v-mismatch per window [0-20, 20-60, 60-150, 150-500]:', per_phase_virtual(d))
# where is |pre|>1.5 for robot0 by window (train)
pre_tr = P_tr[...,0:7]
print('share |pre|>1.5 by window train:', [round(float((np.abs(pre_tr[:,a:b])>1.5).mean()),3) for a,b in [(0,20),(20,60),(60,150),(150,500)]])
pre_tg = P_tg[...,0:7]
print('share |pre|>1.5 by window target:', [round(float((np.abs(pre_tg[:,a:b])>1.5).mean()),3) for a,b in [(0,20),(20,60),(60,150),(150,500)]])
```