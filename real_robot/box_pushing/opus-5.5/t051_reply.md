HYPOTHESIS: The main cause is the target controller's ±0.15 velocity cap together with the real Spot's slower response. A possible further factor is that the observed box centre or surface in the target is offset from the real box (mocap frame), so the forearm point reads up to ~4 cm closer to the box during pushes than in training.

During training contacts (forearm force > 5 N) the forearm midpoint sits 0.07-0.14 m outside the box footprint (median 0.10 m), reflecting the forearm's thickness and angle. In the target's pushing steps it reads 0.06 m (p10 -0.004 m, i.e. inside the footprint). The selection criteria differ, though: the target has no force sensor, so I used near_box & box moving, which is biased towards closer points. For a fair comparison I will apply exactly the same criterion to both environments (near_box & box speed > 0.03 m/s, upright box). For training I will also add the force-based subset. If the target still reads a few cm closer under the same criterion, the box observation is offset; correcting it would be an input-bias edit to ee_to_box (box frame). If the distributions match, the earlier gap was a selection artefact.

```python
sp_tr=np.concatenate([np.r_[0,np.hypot(*np.diff(tr['box_pose'][k,:int(tr['length'][k]),:2],axis=0).T)/0.02] for k in range(100)])
# smooth train speed similarly (15-step)
sp_tr_s=[]
for k in range(100):
    n=int(tr['length'][k]); bp=tr['box_pose'][k,:n]; ker=np.ones(15)/15
    bx=np.convolve(bp[:,0],ker,'same'); by=np.convolve(bp[:,1],ker,'same'); sp_tr_s.append(np.r_[0,np.hypot(np.diff(bx),np.diff(by))/0.02])
sp_tr_s=np.concatenate(sp_tr_s)
m_same_tr=(sp_tr_s>0.03)&Ntr&(np.abs(Otr[:,30])>0.95)
print('SAME criterion (near & moving): train pct 10/50/90', np.percentile(sd_tr[m_same_tr],[10,50,90]).round(3), ' n', m_same_tr.sum(), '  frac F>5 among them %.2f'%(FF[m_same_tr]>5).mean())
print('                                target pct 10/50/90', np.percentile(sd_tg[m_tg],[10,50,90]).round(3), ' n', m_tg.sum())
# by which face: forearm point position in box frame (which side)
def face(pb):
    hx,hy=0.355/2,0.6/2
    return np.where(np.abs(pb[:,0])/hx > np.abs(pb[:,1])/hy, np.where(pb[:,0]>0,'+x','-x'), np.where(pb[:,1]>0,'+y','-y'))
for lab,pb,sd,m in [('train',pb_tr,sd_tr,m_same_tr),('target',pb_tg,sd_tg,m_tg)]:
    f=face(pb[m]); s=sd[m]
    print(lab, {ff: (int((f==ff).sum()), np.round(np.median(s[f==ff]),3)) for ff in ['+x','-x','+y','-y']})
```