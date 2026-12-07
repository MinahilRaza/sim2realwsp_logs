HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.5 cm constant bias along the finger axis because its lateral command blends a relative (gripper-to-cube) term with an absolute pull toward y ≈ −1.5 cm; the pull also anchors the arm while holding, so the robust fix is to rebalance the two pathways — but the rebalancing must not disturb the gripper-closing logic, which also reads the lateral inputs.

The extra joint-2 saturation is just the stronger lateral tracking command being capped (those states already had a2 ≈ 0.85 under M0), which is benign, but the early positive gripper commands are not: under M1 six training episodes accumulate a positive-a7 integral > 0.5 (max 4.1 ≈ 11 mm of half-opening loss before arrival), which would defeat the purpose. I need to find which component (absolute-pull compression f, relative gain k, or the gate) triggers early closing and in which situations (far +y cubes, where the original network's close decision is already near threshold); I will examine the worst episodes' a7 traces under base/M0/M1 and the f-only and k-only variants.

```python
Wf = compress_abs_lateral(Wbase, 0.5); Wk = gain_g2c_y(Wbase, 1.3)
def early_pos_integral(Wd):
    S=[]
    for i,t in zip(tr.ep,tr.t):
        t=int(t); seg=otr[i,20:t-8]; a=act_w(Wd,seg)[:,7] if len(seg) else np.zeros(1); S.append(np.clip(a,0,None).sum())
    return np.array(S)
for lab,Wd in [('f=0.5 only',Wf),('k=1.3 only',Wk),('M0',M0),('M1',M1)]:
    S=early_pos_integral(Wd); print('%-11s early pos-a7 integral: mean %.3f max %.3f eps>0.5: %d -> %s' % (lab, S.mean(), S.max(), (S>0.5).sum(), list(tr.ep.values[S>0.5])))
S1=early_pos_integral(M1); worst=tr.ep.values[np.argsort(-S1)[:3]]
for e in worst:
    t=int(dtr.t[e]); seg=otr[e,20:t]; 
    print('ep %d onset %d cube xy (%.3f,%.3f) rel %.0f ; steps 20..%d: a7 base/M1 (every 4th), g2c_y, |g2c|' % (e,t,otr[e,0,0],otr[e,0,1],tr.set_index("ep").rel[e],t))
    ab=act_w(Wbase,seg)[:,7]; am=act_w(M1,seg)[:,7]; af=act_w(Wf,seg)[:,7]; ak=act_w(Wk,seg)[:,7]
    idx=np.arange(0,len(seg),4)
    print('   base', np.round(ab[idx],2)); print('   f   ', np.round(af[idx],2)); print('   k   ', np.round(ak[idx],2)); print('   M1  ', np.round(am[idx],2))
    print('   g2c_y', np.round(seg[idx,8],3)); print('   |g2c|', np.round(np.linalg.norm(seg[idx,7:10],axis=1),3)); print('   eef_y', np.round(seg[idx,46],3))
```