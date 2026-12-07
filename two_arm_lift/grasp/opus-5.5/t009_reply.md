HYPOTHESIS: robot0's gripper in the target responds more slowly to commands (ramp or drive about half as fast at the start of motion). Its steady grip geometry is unchanged, and the policy's timed sequence (lift soon after closing) and its re-grasp behaviour then lead to bad grasps and drops.

The gap distributions during grasps are almost the same in both environments (robot0 median 0.0273 against 0.0276), so the steady squeeze is not clearly weaker. The peak finger speeds are also similar overall, but the start of each motion is clearly slower in the target. I need a sharper model of robot0's gripper dynamics. I will take free-air steps (fingers not near either limit, no contact with the handle) and relate the per-step finger displacement to the current and recent gripper commands, by sign and by magnitude, in both environments. This tells me whether the target gripper is magnitude-sensitive, rate-limited, delayed or lower-gain. That matters because only some of those can be compensated through the network's a[7] output.

```python
def free_air_table(d, nE, robot=0):
    rows=[]
    qi = 65 if robot==0 else 115; ai = 7 if robot==0 else 15; gi = 2 if robot==0 else 3
    for e in range(nE):
        o=d['obs'][e]; a=d['actions'][e]; ph=d['phases'][e]
        q=o[:,qi]; v=o[:,qi+2]
        for t in range(2,499):
            if ph[t,gi] or ph[t-1,gi]: continue
            if not (0.012<q[t]<0.036): continue
            rows.append((a[t,ai], a[t-1,ai], a[t-2,ai], v[t], q[t+1]-q[t]))
    return np.array(rows)
FA_tr = free_air_table(tr,100,0); FA_tg = free_air_table(tg,20,0)
FA1_tr = free_air_table(tr,100,1); FA1_tg = free_air_table(tg,20,1)
for nm, A in [('r0 train',FA_tr),('r0 target',FA_tg),('r1 train',FA1_tr),('r1 target',FA1_tg)]:
    s = np.sign(A[:,0]); same = (np.sign(A[:,1])==s)&(np.sign(A[:,2])==s)
    print(nm, len(A))
    for sg in [-1,1]:
        m = same&(s==sg)
        for lo,hi in [(0,0.3),(0.3,0.7),(0.7,1.01)]:
            mm = m&(np.abs(A[:,0])>=lo)&(np.abs(A[:,0])<hi)
            if mm.sum()>5: print('   sign',sg,'|a| in',(lo,hi),'n',mm.sum(),'dq mean %.5f sd %.5f'%(A[mm,4].mean(),A[mm,4].std()), 'v %.4f'%A[mm,3].mean())
```