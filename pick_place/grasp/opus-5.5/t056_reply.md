HYPOTHESIS: The target gripper's ramp is about 3x slower. The policy times its grasp as "descend to grasp height (about 5.5 cm above the carton centre) while closing, then start a slow lift". It reads the fingers through their velocity, and in training contact coincides with the turnaround. In the target, the fingers are still at 6.3-7.3 cm width when the hand turns around. The lift then outruns the slow fingers, and they miss the carton.

Run 54 shows the hand turning around at essentially the same height in both environments. The eef z at the turnaround is 0.933-0.938 in target premature lifts and 0.925-0.934 in training. Lift starts 6-8 steps after close onset in both. The difference is the finger width at that moment: about 0.053-0.055 in training (nearly at contact) against 0.063-0.073 in the target.

My earlier temporal swap test could only see fast-changing features such as joint_acc, so a position-based turnaround would have been invisible to it. I will now sweep the finger inputs at the target lift-initiation states under Fix A. Width and finger velocity are set to a range of values with everything else held fixed. This shows how strongly each can hold the arm at grasp height. If a wider width clearly holds and a narrower one lifts, the policy already has a width-gated hold that the timer overrides. If neither input can stop the lift at any plausible value, the lift is set by position and timing, and a sensor-level fix alone cannot prevent it.

```python
init_states = [(3,148),(7,76),(8,60),(9,70),(22,80),(0,78),(18,83),(21,60),(10,62),(14,89)]
widths=[0.08,0.075,0.07,0.065,0.06,0.055,0.05]
vels=[0.0,-0.02,-0.04,-0.06]   # raw per-finger-pair width velocity in TARGET units (scaled by Fix A internally)
print('dz under Fix A; rows: width; cols: target width-vel', vels)
for s,t in init_states:
    e=int(np.where(seeds_tg==s)[0][0]); o=tg['obs'][e,t].copy()
    w0=o[60]-o[61]; v0=o[62]-o[63]
    print('seed',s,'t',t,'actual w %.3f v %.3f'%(w0,v0))
    for w in widths:
        row=[]
        for v in vels:
            oo=o.copy(); oo[60]=w/2; oo[61]=-w/2; oo[62]=v/2; oo[63]=-v/2
            row.append(round(float(dz_of(Wc,oo[None])[0]),1))
        print('   w=%.3f'%w,row)
```