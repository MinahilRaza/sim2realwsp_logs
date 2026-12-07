HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 60 shows the risk of the variable lead. In about 21% of training trajectories F1g's lead exceeds 10 steps. In those cases the predicted contact would happen with the handle 9 mm below the grip site (median; p10 21 mm below), outside the reference grasp range of -6 to +17 mm. The 79% normal-lead cases contact at reference-like offsets (median +7 mm).

So in the long-lead cases the policy hovers above the handle before its final descent, and closing during the hover would grip above the bar. A good anticipation should lead the policy's own close decision by a roughly constant number of steps, not by a constant pre-activation offset.

To design that, I need to know what the policy is doing during the hover. I will check whether long leads correlate with the pot's yaw, which would indicate wrist alignment, and which of robot0's joints move during the hover. I will also check whether the eef's vertical motion separates hover from final descent.

If the hover is a wrist-alignment phase (large |yaw|, joint 7 moving, little vertical motion), then the offset should be gated by "descending" rather than applied while hovering.

```python
def yaw_of(q):  # q = (x,y,z,w)
    x,y,z,w=q[...,0],q[...,1],q[...,2],q[...,3]; return np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
yaw_tr=yaw_of(obs_tr[:,0,3:7])
okl=on_g>=0
print('corr(lead, |yaw|):', np.corrcoef(lead[okl],np.abs(yaw_tr[okl]))[0,1].round(3), '| corr(lead, yaw):', np.corrcoef(lead[okl],yaw_tr[okl])[0,1].round(3))
print('|yaw| median: lead>10', np.median(np.abs(yaw_tr[okl&(lead>10)])).round(1), ' lead<=10', np.median(np.abs(yaw_tr[okl&(lead<=10)])).round(1))
# hover window = [new onset, orig onset) for lead>10 episodes; compare joint speeds and eef vertical velocity vs final 8 steps before orig onset
jv_h=[];jv_f=[];vz_h=[];vz_f=[];dz_h=[];dz_f=[]
for e in np.where(okl&(lead>10))[0]:
    a,b=on_g[e],base_tr['onset'][e]
    jv_h.append(np.abs(obs_tr[e,a:b-8,40:47]).mean(0)); jv_f.append(np.abs(obs_tr[e,b-8:b,40:47]).mean(0))
    vz_h.append(np.diff(obs_tr[e,a:b-7,56]).mean()*1000); vz_f.append(np.diff(obs_tr[e,b-8:b+1,56]).mean()*1000)
    dz_h.append(obs_tr[e,a:b-8,15].mean()); dz_f.append(obs_tr[e,b,15])
print('robot0 |joint vel| per joint, hover part:', np.mean(jv_h,0).round(3)); print('robot0 |joint vel| per joint, last 8 steps before orig onset:', np.mean(jv_f,0).round(3))
print('eef vz mm/step hover:', np.round(np.median(vz_h),2), ' final:', np.round(np.median(vz_f),2), '| dz (handle-eef z) hover', np.round(np.median(dz_h),3), ' at orig onset', np.round(np.median(dz_f),3))
# normal-lead episodes: vz during the lead window
vz_n=[np.diff(obs_tr[e,on_g[e]:base_tr['onset'][e]+1,56]).mean()*1000 for e in np.where(okl&(lead>=3)&(lead<=10))[0]]
print('normal-lead eps: eef vz in lead window median', np.round(np.median(vz_n),2), 'n', len(vz_n))
```