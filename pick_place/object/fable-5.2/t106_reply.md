HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

Scaling the model's arm response and finger rate by ±20% leaves the main conclusion intact: shallow closures stay at 0–1%, and the fingers never reach 28 mm shallower than 2.1 cm. What moves is the palm-first share: 2% with a slower arm (but 11% aborts), 26% nominal, 59% with a faster arm. So the fix is robust on the side that is proven fatal, and its main uncertainty is how often the hand reaches the carton top before the fingers finish closing.

That makes the cost of deep grasps the deciding question for the release depth. My only evidence against deep touches is training first touches at 3 cm or more succeeding 4 of 6 times, which is thin. I will look at the training recordings more directly: success rate against the depth at which both pads first grip the carton, and the same for the depth at the last pre-lift step, plus what happened in the deep cases that failed. If grasps at 3.0–3.3 cm succeed about as often as those at 1.75–3.0 cm, I keep d0 = 0.014; if they are clearly worse, I will move the release a few millimetres shallower, which the sensitivity run shows still leaves margin over 1.75 cm.

```python
def grasp_depths(d):
    rows=[]
    for e in range(d['obs'].shape[0]):
        o=d['obs'][e].astype(np.float64); ph=d['phases'][e]; g=ph[:,1]; top=Z_FLOOR+TOP_RATIO*(o[5,9]-Z_FLOOR); fm=first_move(d,e)
        dep=(top-o[:,51])*100; f=0.5*(o[:,60]-o[:,61])*1000
        if not g.any(): rows.append((e,bool(d['success'][e]),fm,dep[fm-1],np.nan,np.nan,np.nan,np.nan,np.nan,False)); continue
        # obs at t+1 is the state after step t (phases are recorded after the step)
        g1=int(np.argmax(g)); t=min(g1+1,499)
        lifted=ph[:,2]; l1=int(np.argmax(lifted)) if lifted.any() else -1
        # deepest point reached between first touch and lift (or +15 steps)
        w=slice(max(fm-1,0),(l1+1 if l1>0 else min(fm+15,499))); 
        tilt=quat_tilt(o[t:t+1,10:14])[0]
        rows.append((e,bool(d['success'][e]),fm,dep[fm-1],dep[t],f[t],dep[w].max(),tilt,(o[t,9]-o[5,9])*100,lifted.any()))
    return pd.DataFrame(rows,columns=['ep','succ','fm','touch_depth','grasp_depth','grasp_halfgap','max_depth_before_lift','carton_tilt_at_grasp','carton_rise_at_grasp','lifted'])
gtr=grasp_depths(tr); gtg=grasp_depths(tg)
print('TRAIN success vs depth below top at first two-pad grasp (carton tilt < 15 deg at that time):')
ok=gtr[(gtr.carton_tilt_at_grasp<15)&(gtr.carton_rise_at_grasp.abs()<1.0)]
for lo_,hi_ in ((-9,1.0),(1.0,1.75),(1.75,2.5),(2.5,3.0),(3.0,3.2),(3.2,9)):
    m_=(ok.grasp_depth>=lo_)&(ok.grasp_depth<hi_); print('   grasp depth %5.2f..%5.2f: n=%2d success %.2f lifted %.2f'%(lo_,hi_,m_.sum(),ok[m_].succ.mean() if m_.sum() else np.nan,ok[m_].lifted.mean() if m_.sum() else np.nan))
print('TRAIN success vs deepest site depth between first touch and lift:')
for lo_,hi_ in ((-9,1.75),(1.75,2.5),(2.5,3.0),(3.0,3.3),(3.3,9)):
    m_=(gtr.max_depth_before_lift>=lo_)&(gtr.max_depth_before_lift<hi_); print('   max depth %5.2f..%5.2f: n=%2d success %.2f'%(lo_,hi_,m_.sum(),gtr[m_].succ.mean() if m_.sum() else np.nan))
print('TRAIN episodes with first-touch depth >= 3.0:'); print(gtr[gtr.touch_depth>=3.0].round(2).to_string())
print('TARGET:'); print(gtg.assign(seed=[int(s) for s in tg['seed']]).sort_values('succ').round(2).to_string())
print('train: never grasped %d (success %.2f) | grasp with tilted/moved carton %d (success %.2f)'%(gtr.grasp_depth.isna().sum(),gtr[gtr.grasp_depth.isna()].succ.mean(),((gtr.carton_tilt_at_grasp>=15)|(gtr.carton_rise_at_grasp.abs()>=1.0)).sum(),gtr[(gtr.carton_tilt_at_grasp>=15)|(gtr.carton_rise_at_grasp.abs()>=1.0)].succ.mean()))
```