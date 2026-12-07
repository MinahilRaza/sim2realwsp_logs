HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's phase-driven descent brings the open fingers to bar height before lateral alignment, so the outer finger lands on top of the raised bar. The lower pot bottom also shrinks the lift margin.

With canonical quat_site and the integrator gripper model, the surrogate now tracks the training approach closely: median 3.6 / 1.1 mm at step 15, 4.9 / 1.8 mm at step 20. In the target it tracks until the recorded contacts begin (step ≈ 10-20), which is expected because the surrogate has no pot collision. To score approach paths I need a contact criterion calibrated on recorded data. I'll take as proxy the radial misalignment (offset across the bar, along the pot-centre-to-handle axis) at the moment the grip site first comes within 2 cm above the bar centre (g2h z > -0.02). I'll compute it per robot for all 100 training and 20 target episodes and relate it to whether that robot later grasps (grasp phase within 100 steps) or stalls on the bar. A clear threshold, e.g. |radial| > 2 cm leading to a stall, gives a criterion for judging edited approaches in the surrogate.

```python
def align_at_bar(O, r, zthr=-0.02):
    g=g2h(O,r); ax=handle_axis(O,r)
    t=np.where(g[:,2]>zthr)[0]
    if len(t)==0: return -1,np.nan,np.nan
    t=t[0]; radial=-(g[t,0:2]*ax[t]).sum()   # positive = gripper inboard of the bar (towards pot centre)
    tang=np.linalg.norm(g[t,0:2]-(g[t,0:2]*ax[t]).sum()*ax[t])
    return t,radial,tang
rows=[]
for nm,D,OO in [('train',tr,O_tr),('target',tg,O_tg)]:
    for e in range(len(OO)):
        for r in (0,1):
            t,rad,tan=align_at_bar(OO[e],r)
            gf=D['phase_first_step'][e,2+r]
            rows.append(dict(env=nm,e=e,r=r,t=t,radial=rad,tang=tan,grasp_by100=(gf>=0 and gf<100), succ=bool(D['success'][e])))
AL=pd.DataFrame(rows)
for nm in ('train','target'):
    d=AL[AL.env==nm]
    bins=[-0.2,-0.01,0.0,0.01,0.02,0.03,0.04,0.2]
    d=d.assign(rb=pd.cut(d.radial,bins))
    print(nm); print(d.groupby('rb').grasp_by100.agg(['mean','count']).round(2).T.to_string())
print(AL[AL.env=='target'][['e','r','t','radial','tang','grasp_by100']].round(3).to_string())
```