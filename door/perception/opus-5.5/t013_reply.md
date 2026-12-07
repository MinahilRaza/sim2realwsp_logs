HYPOTHESIS: The target's handle_pos sensor has a constant world-frame offset of +1.00 cm in x (±0.01 cm; y and z ≈ 0) plus 3 mm white noise. The +1 cm x error shifts the policy's approach set point, so the gripper collides with the handle and stalls.

The normalised handle inputs never come near the ±10 clip (max |z| 4.8), so a layer-0 bias shift cancels the sensor offset exactly: tanh(W0·(x − δ) + b0) = tanh(W0·x + (b0 − W0·δ)). The pooled pre-contact bias is (10.0, 0.0, −0.2) mm with SE 0.1 mm. The handle_to_eef column carries about twice the handle_pos column's share of the bias effect, and the shift is spread over many units (max |Δpre| 0.24), so the handle-x reading is distributed, not a single unit. Before committing, I'll check that the offset holds later in the episode, during handle turning and door opening, not just pre-contact. Within matched episodes the door placement is identical, so the true handle−door offset is a function of (hinge, handle angle) only. I'll interpolate it from the training episode and compare the target readings at matching (hinge, handle_qpos). A residual of about +1 cm x in all phases means the offset is a constant sensor bias and the same correction applies throughout.

```python
from scipy.interpolate import griddata
resid=[]
for i in range(20):
    if not (tr['success'][i] and tg['success'][i]): continue
    otr=o_tr[i]; otg=o_tg[i]
    off_tr = otr[:,3:6]-otr[:,0:3]; off_tg=otg[:,3:6]-otg[:,0:3]
    pts_tr = np.c_[otr[:,6], otr[:,13]]; pts_tg=np.c_[otg[:,6], otg[:,13]]
    for phase,(lo,hi) in {'turning':(0.3,1.5),'open':(1.5,2)}.items():
        m = (np.abs(otg[:,13])>lo)&(np.abs(otg[:,13])<hi)
        pred = np.stack([griddata(pts_tr, off_tr[:,k], pts_tg[m], method='linear') for k in range(3)],1)
        ok = ~np.isnan(pred).any(1)
        if ok.sum()>5: resid.append((i,phase,ok.sum(),*(off_tg[m][ok]-pred[ok]).mean(0).round(4), *(off_tg[m][ok]-pred[ok]).std(0).round(4)))
print(pd.DataFrame(resid,columns=['ep','phase','n','bx','by','bz','sx','sy','sz']).to_string())
```