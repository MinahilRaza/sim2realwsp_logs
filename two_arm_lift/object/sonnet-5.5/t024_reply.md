HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy descends open-loop at a fixed rate while aligning laterally by feedback, so the gripper reaches bar/rim height about 10 steps earlier and 1.4 cm more misaligned than in training. The fingers (spread about 8 cm) then land on the bar or rim instead of straddling the bar. The lower pot bottom also shrinks the lift margin.

When the grip site first comes within 2 cm above the bar centre, the training approach is inboard by only about 1-2 cm, typically at step ≈ 24. In the target this happens at step ≈ 12-17 with 4-9 cm inboard misalignment. The fingers then span the gap between the pot wall and the bar and rest on top of both (the bar centre lies 7.5 cm outside the wall, the open fingers span 8 cm or more). So the repair has to make the approach descend more slowly relative to its lateral alignment. The lateral part is already feedback-driven (about 0.3 mm command per mm of misalignment) and needs no change.

I'll look inside the network for what carries the descent drive. I'll project each layer-1 unit's output weights onto the Cartesian "down" direction (via the Jacobian at each state) and compare unit contributions in approach (pre-grasp), lift and hold states. If a group of units drives descent mainly before grasp, scaling it is a targeted "act less strongly" edit. If descent and lift share the same units, I'll need a different lever, such as a geometry-gated bias.

```python
Wt = {k: load_original(k) for k in NAMES}
def unit_contrib(Wd, obs, r):
    x,p0,h0,p1,h1,out = policy_forward(Wd, obs)
    h1=np.asarray(h1)
    rows=slice(0,7) if r==0 else slice(8,15); qs=slice(19,26) if r==0 else slice(69,76); P=P0 if r==0 else P1
    Jz=np.array([jac(q,P)[2] for q in obs[:,qs]])*0.05   # [N,7]
    W2r=Wd['W2'][rows]   # [7,256]
    contrib = np.einsum('nk,kj,nj->nj', Jz, W2r, h1)  # cmd_z contribution per unit (pre-clip, m)
    return contrib, h1
ph_tr=tr['phases']
appr=[]; lift=[]; hold=[]
for e in range(100):
    g0=pf_tr[e,2]; g1=pf_tr[e,3]; gfirst=min([g for g in (g0,g1) if g>=0], default=-1)
    if gfirst>10: appr.append(O_tr[e,5:gfirst-2:2])
    lf=pf_tr[e,4]
    if lf>=0: lift.append(O_tr[e,lf:lf+25:3])
    if tr['success'][e]: hold.append(O_tr[e,300:500:20])
Sa=np.concatenate(appr); Sl=np.concatenate(lift); Sh=np.concatenate(hold)
print('n states approach/lift/hold', len(Sa),len(Sl),len(Sh))
for r in (0,1):
    ca,_=unit_contrib(Wt,Sa,r); cl,_=unit_contrib(Wt,Sl,r); ch,_=unit_contrib(Wt,Sh,r)
    ma,ml,mh=ca.mean(0)*1000,cl.mean(0)*1000,ch.mean(0)*1000
    print('robot',r,'total cmd_z mm (pre-clip, excl bias) approach',ma.sum().round(1),'lift',ml.sum().round(1),'hold',mh.sum().round(1))
    order=np.argsort(ma)[:15]
    print('  top descent units in approach:', [(int(j), round(ma[j],1), round(ml[j],1), round(mh[j],1)) for j in order])
    order2=np.argsort(-ml)[:10]
    print('  top lift units:', [(int(j), round(ma[j],1), round(ml[j],1), round(mh[j],1)) for j in order2])
```