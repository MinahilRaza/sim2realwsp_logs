HYPOTHESIS: Rigid contacts in the target make the learned grasp geometry fail: the policy closes while still moving laterally (~1 cm overshoot at contact) with arbitrary yaw, so corner/off-centre grasps slip out or wedge, and the resulting asymmetric finger states (|g0+g1|≈0.02, above the training 99.9th percentile of 0.016) are out-of-distribution inputs in which the network stops lifting.

The counterfactual confirms the asymmetry mechanism for ep6/ep16/ep18: reading the fingers symmetrically (same separation, zero asymmetry) turns the stuck actions into lift-like motions (predicted eef dz 0.17→1.02 mm/step in ep6, 0.24→1.21 in ep16, -0.28→+0.34 in ep18; target lift phases predict 1.3–1.4 mm/step), while changing the training actions in only 0.75% of steps (gripper sign flips 0.07%), so a symmetric-finger input edit is a strong candidate (Edit B) that I will build next. Before that I want to understand the lateral offset at contact, which drives the pop-outs and wedges: I will check whether the offset at finger contact is mostly inherited from the arm's lateral velocity at the moment of closing (momentum/lag during the final descent) rather than commanded, and re-test (with the current weights) whether scaling the gripper_to_cube x,y inputs raises the centring gain without triggering premature closing. If contact offset ≈ offset at closing + velocity×lag, slowing the arm or raising the centring gain are the two candidate levers; the measured a7 sign changes in the approach will tell whether gain scaling is safe.

```python
# (1) closing dynamics in training: offset at t_close, lateral velocity, offset at contact (sep starts dropping)
rows=[]
for e in range(100):
    o=otr[e]; a=atr[e]; s=grasp_stats(otr,atr,e); tc=s['t_close']
    if tc<0: continue
    sep=o[:,56]-o[:,57]; tcon=np.where((np.arange(500)>tc)&(sep<0.075))[0]; tcon=tcon[0] if len(tcon) else tc+6
    v=(o[tc,45:47]-o[tc-2,45:47])/2*1000  # mm/step lateral eef velocity
    rows.append([tc,tcon-tc,*(o[tc,7:9]*1000),*v,*(o[tcon,7:9]*1000),*deef(a[tc:tc+1])[0,:2]])
R=np.array(rows)
print("train: contact lag (steps) mean %.1f; |off| at close %.1f mm, at contact %.1f mm; lateral speed at close %.2f mm/step"%(R[:,1].mean(),np.linalg.norm(R[:,2:4],axis=1).mean(),np.linalg.norm(R[:,6:8],axis=1).mean(),np.linalg.norm(R[:,4:6],axis=1).mean()))
pred_off=R[:,2:4]+R[:,4:6]*R[:,[1]]
print("corr(off_contact, off_close+v*lag) x %.2f y %.2f ; corr(off_contact, off_close) x %.2f y %.2f"%(np.corrcoef(R[:,6],pred_off[:,0])[0,1],np.corrcoef(R[:,7],pred_off[:,1])[0,1],np.corrcoef(R[:,6],R[:,2])[0,1],np.corrcoef(R[:,7],R[:,3])[0,1]))
print("mean eef velocity at close (x,y) %s mm/step; mean commanded lateral (x,y) %s mm/step; mean off at contact %s"%(np.round(R[:,4:6].mean(0),2),np.round(R[:,8:10].mean(0),2),np.round(R[:,6:8].mean(0),1)))
print("a7 first positive (3 consecutive) at t_close mean %.1f; eef z at close %.4f"%(R[:,0].mean(), np.mean([otr[e,int(R[i,0]),47] for i,e in enumerate(range(100)) if True][:len(R)])))
# (2) re-test g2c x,y input scaling with current W: centring gain and premature closing
W0c=load('W0')
pre=[]  # near-cube pre-close states in training: d<0.03, fingers open, t<t_close
for e in range(100):
    s=grasp_stats(otr,atr,e); tc=s['t_close']; o=otr[e]
    t=np.where((np.linalg.norm(o[:,7:10],axis=1)<0.03)&(np.arange(500)<tc)&(o[:,56]>0.037))[0]; pre+=[(e,tt) for tt in t]
Opre=np.array([otr[e,t] for e,t in pre]); print("pre-close near states:",len(Opre))
appr=otr[:,20:95].reshape(-1,60)  # approach observations
for k in [1.0,1.5,2.0,3.0]:
    Wk=dict(W); Wk['W0']=W0c.copy(); Wk['W0'][:,7:9]*=k
    ak=policy_act(Wk,Opre); dl=deef(ak)[:,:2]; off=Opre[:,7:9]*1000
    sx=np.polyfit(off[:,0],dl[:,0],1)[0]; sy=np.polyfit(off[:,1],dl[:,1],1)[0]
    aa=policy_act(Wk,appr); a7pos=(aa[:,7]>0).mean()
    # earliest t with 3 consecutive a7>0 per episode (d<0.04)
    tcs=[]
    for e in range(100):
        a=policy_act(Wk,otr[e,:120]); d=np.linalg.norm(otr[e,:120,7:10],axis=1)
        c=np.where((a[:-2,7]>0)&(a[1:-1,7]>0)&(a[2:,7]>0))[0]; tcs.append(c[0] if len(c) else 120)
    print("k=%.1f: centring slope x %.3f y %.3f (mm/step per mm); approach frac a7>0 %.3f; mean first-close t %.1f (orig data %.1f); d at first close %.1f mm"%(k,sx,sy,a7pos,np.mean(tcs),R[:,0].mean(),np.mean([np.linalg.norm(otr[e,min(tcs[e],119),7:10])*1000 for e in range(100)])))
```