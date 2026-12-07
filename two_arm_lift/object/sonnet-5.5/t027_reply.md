HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). During the approach the policy drives the shoulder joint (joint 1) far into saturation (pre-clip median +2.7 / +2.2), giving a fixed maximal descent rate independent of handle height. The open gripper therefore reaches the raised bar/rim before lateral alignment and lands on it.

The pre-clip outputs show joint 1 is the descent motor: +2.2-3.6 in approach, about +1 in the target stall, -1.2 to -1.7 in lift, about 0 in hold. Neither a small bias nor a row rescale gives a clean fix, because a bias large enough to matter in approach would saturate the hold, and a rescale weakens the lift. To find what the network bases this drive on, I'll do an occlusion analysis on approach states: set each observation field's normalised input to its training mean (x = 0) and measure the change in joint-1 pre-clip output and in Cartesian cmd z, for both robots. The fields with large effects are the network's evidence for "keep descending". If those are proprioceptive or time-like (gripper state, joint velocities) rather than handle-relative, that confirms that height anticipation is missing.

```python
fields=list(OBS_FIELDS.keys())
def occl(Wd, SS, r):
    base=preclip(Wd,SS); jrow=1 if r==0 else 9
    a0=np.clip(base,-1,1); c0=cmd_disp(SS,a0,r)[:,2]
    res=[]
    for f in fields:
        sl=OBS_FIELDS[f]; m=SS.copy(); m[:,sl]=mean[sl]
        o=preclip(Wd,m); a=np.clip(o,-1,1); c=cmd_disp(m,a,r)[:,2] if not (f.startswith('robot') and ('joint' in f or 'eef' in f)) else cmd_disp(SS,a,r)[:,2]
        res.append((f, (o[:,jrow]-base[:,jrow]).mean(), (c-c0).mean()*1000))
    return sorted(res,key=lambda z:-abs(z[1]))
for r in (0,1):
    res=occl(Wt,Sa,r)
    print('robot',r,'occlusion on approach: (field, d joint1 preclip, d cmd_z mm)')
    for f,dj,dc in res[:10]: print('   ',f,round(dj,2),round(dc,1))
```