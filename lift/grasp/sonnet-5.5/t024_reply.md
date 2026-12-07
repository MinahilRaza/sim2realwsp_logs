HYPOTHESIS: the heavier target cube slips and creeps out of marginal grasps (cube drifting along the pad width and downward relative to the hand); drops and failed first attempts both come from this, and the policy does little to correct the drift.

The lift command in target ep 6 is only 0.3-0.5 mm/step versus 1.4-1.8 in the training twin because the hand sits 1.9 cm higher relative to the cube, so grasp depth strongly modulates the policy's lift. To see what precedes a drop and whether it follows a steady drift, I'll look at the training episodes with late drops (8, 22, 38, 86, 89) and the target drops (0, 8): g2c x, y, z, gap and tilt in the 60 steps before the drop, to find a precursor signal and any difference between train and target drift rates.

```python
def pre_drop(d, e, label, win=60, step=10):
    s = d['is_success'][e].astype(int)
    tr_ = np.where((s[:-1]==1)&(s[1:]==0))[0]
    if len(tr_)==0: return
    td = tr_[-1] if label.startswith('train') else tr_[0]
    td = tr_[0]
    print(f'{label} ep{e}: first drop at {td}; rows: t-rel | g2c x,y,z (mm) | gap(mm) | tilt | cube z')
    for t in range(max(td-win,100), td+8, step):
        o = d['obs'][e,t]
        print('  ', t-td, (o[7:10]*1000).round(1), (o[56]-o[57]).round(4), tilt_deg(o[3:7]).round(1), o[2].round(3))
for e in [8,22,38]: pre_drop(tr, e, 'train')
for e in [0,8]: pre_drop(tg, e, 'target')
# average drift rates of g2c x and z during steps 150..300 for held eps, train vs target matched
def drift(d, eps, t0=150, t1=300):
    out=[]
    for e in eps:
        o=d['obs'][e]; 
        out.append(((o[t1,7:10]-o[t0,7:10])*1000/(t1-t0)*100, (o[t1,56]-o[t1,57]-o[t0,56]+o[t0,57])*1000/(t1-t0)*100))
    return np.array([np.r_[a,b] for a,b in out])
dtr_ = drift(tr, ok_eps); dtg_ = drift(tg, ok_eps)
print('drift per 100 steps (mm): [x,y,z,gap]  train mean', dtr_.mean(0).round(2), ' target mean', dtg_.mean(0).round(2))
print('per-ep z drift train', dtr_[:,2].round(2)); print('per-ep z drift target', dtg_[:,2].round(2))
```