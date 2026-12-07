HYPOTHESIS: The target gripper's fingers move ~2.5-3x slower. The policy has no "wait for finger contact" mechanism: its lift, carried by arm-momentum units, starts on schedule and includes lateral motion, and the release is likewise scheduled. Slow fingers miss the carton at grasp and drop it late at release.

The linearised projection in run 23 gave contradictory signs against the direct counterfactual in run 9, so I'll rely on direct forward-pass counterfactuals rather than linearised pathway sums. The geometry is now clearer:
- Gripper-frame z is the approach axis; the carton sits 4.5 ± 1.2 cm along it at grasp.
- y is the axis perpendicular to the fingers, offset 0.6 ± 0.6 cm at grasp in training.
- In target seed 9 the y offset grew from 1.1 to 4.3 cm in the 8 steps after lift onset.

So the lift is "lift and go", and the fingers must be closed within ~2-3 steps of its start: a partial slowdown cannot fix the grasp, the arm must wait for contact. A natural signal for "fingers still closing, no contact yet" is negative gap velocity. Before building on it, I must check where else closing finger motion occurs. In particular, after the carton is placed, a push toward holding or descending could make the hand hit or re-grasp the carton. I'll measure, per phase in both environments, how often the fingers are closing (gap velocity < -0.01 m/s), the hand height above the carton, and the gap.

```python
def phase_seg(P, pfs):
    E=P.shape[0]; seg=np.full((E,500),'',dtype=object)
    for e in range(E):
        g=pfs[e,1]; pl=pfs[e,4]
        for t in range(500):
            if pl>=0 and t>=pl: seg[e,t]='after_place'
            elif P[e,t,1] or (t>0 and P[e,t-1,1]): seg[e,t]='holding'
            elif g<0 or t<g: seg[e,t]='before_grasp'
            else: seg[e,t]='between'   # after a grasp was lost, before place
    return seg
for nm,(o,a,P,pfs) in {'train':(tr['obs'],tr['actions'],tr['phases'],tr['phase_first_step']), 'target':(obs_t,act_t,tg['phases'],tg['phase_first_step'])}.items():
    seg=phase_seg(P,pfs); gv=o[:,:,62]-o[:,:,63]; gap=o[:,:,60]-o[:,:,61]
    dz=o[:,:,51]-o[:,:,9]; d=np.linalg.norm(o[:,:,49:52]-o[:,:,7:10],axis=-1)
    for s in ['before_grasp','holding','between','after_place']:
        m=seg==s
        if m.sum()==0: continue
        c=m&(gv<-0.01)
        print(f'{nm:6s} {s:13s} n={m.sum():6d} frac closing {c.sum()/m.sum():.2f} | when closing: gap med {np.median(gap[c]) if c.any() else np.nan:.3f}, d med {np.median(d[c]) if c.any() else np.nan:.3f}, frac d<0.08 {np.mean(d[c]<0.08) if c.any() else np.nan:.2f}')
```