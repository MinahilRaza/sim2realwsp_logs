HYPOTHESIS: Near-frictionless gripper–handle contact in the target. The network regulates finger opening (close when wide, open when narrow), and in target turning states its set point drifts down to ~2 cm. The fingers squeeze the lever out, the network's finger-gated radial command turns outward, and the hand slides off the lever tip.

No hidden unit cleanly separates approach from turning: the best h0/h1 units have within-phase spreads of ±0.3–0.6, too noisy to gate a gripper shift without side effects. Before designing the gripper edit, I want to know whether the set point is already lower early in target turning, i.e. the regulator reacts to some early target difference, or only drops after the slip. I'll compute, per target and training episode, the network's finger set point (smallest opening at which a7 > 0) alongside the actual finger opening along the turning phase, binned by handle angle. If the target set point starts near the training value (~3.2 cm) and falls as the hand slips, the regulator is reacting to slip-induced states, and a moderate set-point shift should hold the fingers before the slip cascade starts.

```python
for name,O in [('tr',O_tr),('tg',O_tg)]:
    ph=phases(O); out={}
    for e in range(20):
        ts=np.where(ph[e]==1)[0]
        if len(ts)==0: continue
        sp=setpoint(O[e,ts]); hq=O[e,ts,13]
        for lo in [0.05,0.2,0.4,0.6,0.8,1.0]:
            m=(hq>=lo)&(hq<lo+0.2)
            if m.sum(): out.setdefault(lo,[]).append((np.median(sp[m]),O[e,ts[m],60].mean()))
    for lo,v in sorted(out.items()):
        v=np.array(v); print(name,'hq %.2f n_ep %2d  setpoint median %.4f  actual finger %.4f'%(lo,len(v),np.median(v[:,0]),v[:,1].mean()))
```