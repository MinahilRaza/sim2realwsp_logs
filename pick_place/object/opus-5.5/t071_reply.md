HYPOTHESIS: The carton is about 3.7 cm shorter (top 2×(0.8809−0.8624) = 3.7 cm lower). The policy's approach is tuned to the training carton's top: its descent follows proprioception and its close onset follows arm-deceleration and finger-feedback cues, so in about half of target initial states the fingers first close above the shorter carton's top.

The clearance data shows lowering the hand by the physical 3.6–3.7 cm is safe after the grasp. Training releases drop the carton from 7.5–12.5 cm above the floor (target successes 11.7–14.4 cm), and cartons cross between bins with their bottom at least 6.6 cm above the floor (target at least 7.8 cm). A shorter carton gripped deeper hangs higher under the hand: bottom = grip + depth − height. With a 3.7 cm hand shift and a 4.5 cm grasp depth, the carton's bottom would therefore stay about 1.8 cm higher than in training, whereas a 7 cm shift would bring it about 1.6 cm lower. This favours F2 at its physical value plus a small gripper reluctance (option A) over a doubled F2 (option B). Before implementing, I will test how robust the candidates are in the first-close surrogate:
- vary the carton half-height (5.0 to 8.1 cm), to cover heights other than the one assumed;
- use 1.0 and 2.0 cm as well as 1.5 cm for the minimum depth a good grasp needs.
A good candidate should stay well above baseline across these variations without large above-top fractions.

```python
DZH=0.037; DZM=0.0185
cand={'BASE':dict(),'F2 .037':dict(tf=lambda o:remap_h(o,DZH,dzm=DZM)),'A: F2 .037+F1 -0.3':dict(tf=lambda o:remap_h(o,DZH,dzm=DZM),shift=-0.3),
      "A': F2 .037+F1 -0.5":dict(tf=lambda o:remap_h(o,DZH,dzm=DZM),shift=-0.5),'B: F2 .07':dict(tf=lambda o:remap_h(o,0.07,dzm=0.035)),'C: F1 -1.0':dict(shift=-1.0)}
halves=[0.050,0.056,0.062,0.070,0.081]
rows=[]
for lab,kw in cand.items():
    r=[lab]
    for hh in halves:
        res=surrogate2(Worig,Oo,Oa,5,180,0.80+2*hh,dz_milk=(0.80+hh)-0.8809,tf=kw.get('tf'),grip_shift=kw.get('shift',0.0))
        d=np.where(np.isnan(res[:,1]),-1,res[:,1])
        r+= [f"{(d>=0.015).mean():.2f}/{(d<0).mean():.2f}"]
        if abs(hh-0.062)<1e-6: r+=[f"{(d>=0.010).mean():.2f}",f"{(d>=0.020).mean():.2f}"]
    rows.append(r)
print(pd.DataFrame(rows,columns=['cand']+[f'h/2={h}' if h!=0.062 else 'h/2=0.062 (target)' for h in halves[:2]]+['h/2=0.062 (target)','tg >=1cm','tg >=2cm']+[f'h/2={h}' for h in halves[3:]]).to_string())
print('cells: frac first-close >=1.5cm below top / frac above top')
```