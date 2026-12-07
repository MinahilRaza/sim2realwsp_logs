HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The approach is a velocity-mode descent through a saturated shoulder plus lateral feedback on the gripper-to-handle vector. With the bar 2.8 cm closer below and 1.4 cm farther out, the fingers reach the bar/rim top before the lateral gap is closed and stall there.

Amplifying the lateral reading of the gripper-to-handle vector works in the right direction but only partially. At ×4 the target crossing misalignment improves from -5.2 to about -2.8 cm (both arms within 3 cm: 7% → 26%), and training geometry also improves (51% → 83%). But the "within 3 cm at 2 cm above the bar" proxy is crude: target seed 13 grasped without stalling despite crossing at -4.6/-5.7 cm, and training grasps 95% of the time although only half the arms meet the 3 cm rule. Before tuning anything, I want a better-calibrated outcome proxy from the recorded data. I'll define a "stall" as finger contact onset (finger asymmetry) while the gripper is still above the bar (g2h z < -0.01). For each robot-episode in both environments I'll relate it to the radial and tangential offsets at crossing heights of -0.02, -0.015 and -0.01. A threshold that separates stalls from clean straddles in both environments would give a trustworthy criterion for the surrogate.

```python
def stall_info(O,r):
    gq=O[:,65:67] if r==0 else O[:,115:117]; asym=np.abs(gq.sum(1)); g=g2h(O,r)
    t=np.where((asym>0.004)&(g[:,2]<-0.01))[0]
    t_ok=np.where(g[:,2]>0.0)[0]  # got below bar centre
    ts=int(t[0]) if len(t) else 999; tb=int(t_ok[0]) if len(t_ok) else 999
    return ts<tb, ts, tb
rows=[]
for nm,D,OO in [('train',tr,O_tr),('target',tg,O_tg)]:
    for e in range(len(OO)):
        for r in (0,1):
            st,ts,tb=stall_info(OO[e,:200],r)
            rec={'env':nm,'e':e,'r':r,'stall':st}
            for zt in (-0.02,-0.015,-0.01):
                t,rad,tan=align_at_bar(OO[e],r,zt); rec[f'rad{zt}']=rad; rec[f'tan{zt}']=tan
            rows.append(rec)
ST=pd.DataFrame(rows)
print(ST.groupby('env').stall.mean().round(2))
for zt in (-0.02,-0.015,-0.01):
    c=f'rad{zt}'; bins=[-0.2,-0.05,-0.04,-0.03,-0.02,-0.01,0.0,0.2]
    tab=ST.assign(b=pd.cut(ST[c],bins)).groupby(['b']).stall.agg(['mean','count'])
    print('zthr',zt); print(tab.T.round(2).to_string())
```