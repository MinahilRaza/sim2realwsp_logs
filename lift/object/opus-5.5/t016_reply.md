HYPOTHESIS: The target cube is larger and much heavier. While holding, its extra weight is an unanticipated constant load (≈ action offset [0, −0.09, 0, +0.05, 0, +0.05, 0]), and the policy's proportional height feedback (~0.08 lift-drive units per cm) absorbs it by sagging ~0.85 cm. That leaves the cube near or below the 0.84 m threshold. Approach collisions of the bigger cube with the open fingers are a secondary cause.

The sensitivity analysis shows the policy holds height with proportional feedback on absolute positions. Raising cube_z and eef_z by 1 cm lowers the lift drive by 0.046; a consistent 1 cm arm raise via joint 1 removes another ~0.033. That gives a gain k ≈ 0.08/cm, so an extra load of 0.068 predicts a sag of ~0.85 cm, matching the observed 0.9-1.2 cm drop. A feedforward ("anticipation") term gated on the cube being held is therefore the natural fix: it adds the missing torque without changing feedback gains. A gain change or an ungated input shift would alter the approach too. Before building it, I will quantify the secondary approach problem. For all training and target episodes I will detect the first contact (a joint_acc spike) before grasp and record dz (cube − eef) and the lateral offset at that moment, plus whether the gripper closed early. If early high contacts (dz < −0.028) are common in the target and rare in training, the bigger cube's geometry causes them, and I'll consider a second edit.

```python
def first_contact(D,nE,thr=1.0):
    rows=[]
    for e in range(nE):
        o=D['obs'][e]; a=D['actions'][e]
        acc=np.abs((o[:,38:45]-m[38:45])/s[38:45]).max(1)
        # baseline: compare to typical free-motion acc; detect jump in normalized acc diff
        dacc=np.r_[0,np.abs(np.diff(o[:,38:45],axis=0)/s[38:45]).max(1)]
        T=np.where((np.arange(500)>=50)&(dacc>thr))[0]
        t=T[0] if len(T) else -1
        close=np.argmax(a[:,7]>0) if (a[:,7]>0).any() else -1
        rows.append(dict(ep=e,t_contact=t,dz=o[t,9] if t>0 else np.nan,dxy=np.linalg.norm(o[t,7:9]) if t>0 else np.nan,
                         half=o[0,2]-0.81, t_close=close, sep_at_contact=(o[t,56]-o[t,57]) if t>0 else np.nan,succ=D['success'][e],ret=D['episode_return'][e]))
    return pd.DataFrame(rows)
fct=first_contact(tr,100); fcg=first_contact(tg,20)
fct['high']=fct.dz>-0.028; fcg['high']=fcg.dz>-0.028
print('TRAIN: frac high contacts', fct.high.mean(), ' success|high', fct[fct.high].succ.mean(), ' success|not high', fct[~fct.high].succ.mean(), 'ret|high',fct[fct.high].ret.mean(),'ret|nothigh',fct[~fct.high].ret.mean())
print('TARGET: frac high', fcg.high.mean())
print(fcg.round(4).to_string())
print(fct.dz.describe().round(4))
```