HYPOTHESIS: The target carton is shorter, with its top about 3.7 cm lower and the same cross-section, while the policy still closes the gripper at about the same absolute height. Fingers that would grip the body in training therefore close on the narrow gable top or on air in the target.

Lying on its side, the carton centre sits at 0.838 m in both environments, so width and depth are unchanged and only the vertical extent or centre changed. The gripper first closes at roughly the same absolute hand height in matched seeds, which puts it 1-4 cm higher above the carton centre in the target (e.g. seed 25: 9.7 vs 5.3 cm; seed 35: 5.9 vs 3.9 cm). Many failures re-open (opening 0.07 after closing) or pinch thin (seed 35: 1.4 cm). Two readings remain. (a) The carton is shorter, so its top is about 3.7 cm lower. (b) It is the same carton with its origin shifted 1.84 cm, so its top is at the same height. To separate them I'll map finger opening against grip-site height relative to the carton centre for steady closed-gripper states with the carton between the fingers. Under (a), the body-to-thin-top transition moves about 1.9 cm closer to the centre in the target than in training. Under (b) it moves 1.84 cm farther away.

```python
def closed_states(d):
    rows=[]
    for e in range(d['obs'].shape[0]):
        o=d['obs'][e]; a=d['actions'][e]
        dz=o[:,51]-o[:,9]; dxy=np.linalg.norm(o[:,49:51]-o[:,7:9],axis=1)
        q=o[:,60]-o[:,61]; qv=np.abs(o[:,62])+np.abs(o[:,63]); tl=tilt(o[:,S['milk_quat']])
        # closed for last 5 actions
        cl = np.array([ (a[max(t-5,0):t,7]>0.3).all() if t>5 else False for t in range(500)])
        sel = cl&(qv<0.01)&(dxy<0.02)&(tl<15)
        for t in np.where(sel)[0]: rows.append((e,t,dz[t],q[t],d['phases'][e,t-1,1] if t>0 else 0))
    return np.array(rows)
ctr=closed_states(tr); ctg=closed_states(tg)
bins=np.arange(0.0,0.11,0.01)
for name,c in [('train',ctr),('target',ctg)]:
    print(name, len(c))
    for lo in bins:
        m=(c[:,2]>=lo)&(c[:,2]<lo+0.01)
        if m.sum(): print(f'  dz {lo:.2f}-{lo+0.01:.2f} n={m.sum():4d} q med {np.median(c[m,3]):.4f} q10 {np.percentile(c[m,3],10):.4f} q90 {np.percentile(c[m,3],90):.4f} grasp frac {c[m,4].mean():.2f}')
```