HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) destabilises the feedback loop mostly through joints 0, 2, 4 and 6. The 7-14-step limit cycle triggers closing too high on the cube and opens the gripper for several steps at a time, so episodes either miss, drop, or hold the cube with too little height margin.

This corrects part of my story. I had described the late failures as the gripper opening in hold. That holds for seeds 34, 37 and eventually 47, which drop. Seeds 23 and 44 never lose the cube until the end: fingers stay at cube width while the cube sits at 37-42 mm, around the 40 mm limit. Their grasps are high (cube 18 and 23-29 mm below the grip site, against about 0-6 mm in good episodes). The open-command runs do match the limit cycle: mean 3.09 steps (67% ≥ 3) in target against 1.00 (max 2) in training. So grasp height matters, which bears directly on my edit: the +0.065 gripper bias closes earlier and therefore higher, trading away hold margin, and I had not checked that. I measure hold height against grasp height (hold-phase g2c z) across all episodes of both environments and the height where the edited policy's quasi-static vz crosses zero, per grasp-height band. If high grasps rest below 0.84, the bias should go or be reconsidered; if the dependence is weak, it can stay.

```python
def hold_stats(Ob):
    r=[]
    for e in range(Ob.shape[0]):
        h=np.where(Ob[e,:,2]>.835)[0]; h=h[h>150]
        if len(h)>60:
            w=h[:200]; r.append((1e3*np.median(Ob[e,w,9]),1e3*(np.median(Ob[e,w,2])-.8),1e3*(np.median(Ob[e,w,47])-.8),e))
    return np.array(r)
for nm,Ob in [('train',tr['obs']),('target',ta['obs'])]:
    r=hold_stats(Ob); c=np.polyfit(r[:,0],r[:,1],1); print(nm,'n=%d'%len(r),'rest cube height (mm above table) vs grip2cube z: slope %.2f intercept %.1f corr %.2f | g2c z mean %.1f min %.1f | cube z mean %.1f min %.1f | eef z mean %.1f sd %.1f'%(c[0],c[1],np.corrcoef(r[:,0],r[:,1])[0,1],r[:,0].mean(),r[:,0].min(),r[:,1].mean(),r[:,1].min(),r[:,2].mean(),r[:,2].std()))
    for lo,hi in [(-40,-20),(-20,-12),(-12,-6),(-6,0),(0,10)]:
        q=(r[:,0]>=lo)&(r[:,0]<hi); print('    g2c z %d..%d n=%d cube height mean %s min %s'%(lo,hi,q.sum(),np.round(r[q,1].mean(),1) if q.any() else '-',np.round(r[q,1].min(),1) if q.any() else '-'))
# closing height: g2c z when the fingers first pass 62 mm (cube contact) before the first lift, train vs target
for nm,Ob in [('train',O),('target',P)]:
    zz=[]
    for e in range(20):
        f=fw(Ob[e]); k=[t for t in range(40,200) if f[t]<.062]; zz.append(1e3*Ob[e,k[0],9] if k else np.nan)
    print(nm,'grip2cube z when fingers first reach 62 mm:',np.round(zz),'median %.1f'%np.nanmedian(zz))
# quasi-static resting height vs grasp height for the edited policy: shift eef (and joint-kinematic inputs fixed) not possible exactly -> use recorded held states grouped by their own g2c z, v=0
allh=np.concatenate([tr['obs'].reshape(-1,60),ta['obs'].reshape(-1,60)]); fH=allh[:,56]-allh[:,57]; H_=allh[(allh[:,2]>.826)&(fH>.036)&(fH<.062)]
H_=H_[::max(1,len(H_)//6000)]; sH=set_vel(H_,0.)
for lo,hi in [(-40,-20),(-20,-12),(-12,-6),(-6,0),(0,10)]:
    q=(H_[:,9]*1e3>=lo)&(H_[:,9]*1e3<hi)
    if q.sum()<40: print('  g2c z %d..%d n=%d (too few)'%(lo,hi,q.sum())); continue
    for nm,W_ in [('orig',Wo),('edit',Wf)]:
        X=sH[q]; a=np.clip(policy_forward(W_,X)[5][:,:7],-1,1); v=.141*np.array([(Jac(p)@ai)[2] for p,ai in zip(X[:,10:17],a)])*1e3/20
        cz=1e3*(X[:,2]-.8); k=np.polyfit(cz,v,1); print('  g2c z %d..%d n=%d %s: vz at zero speed vs cube height, zero crossing %.1f mm (slope %.2f)'%(lo,hi,q.sum(),nm,-k[1]/k[0] if k[0]<0 else np.nan,k[0]))
```