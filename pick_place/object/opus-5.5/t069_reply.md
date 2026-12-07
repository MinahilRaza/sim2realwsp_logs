HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's approach is tuned to the training carton's top (descent and close timing from proprioception and dynamics), so in about half of target initial states the fingers first close above the shorter carton's top.

Even with the holding width corrected, the full-episode surrogate goes wrong after the grasp: releases happen at x = −0.86 and similar, and predicted training success is 27% against 86% recorded. The most likely causes are my static carton orientation while attached and a poor joint_acc model for joints 2 and 7. I am abandoning it and will use only the validated first-close surrogate plus frame-level checks for post-grasp phases. I will record this in the notes.

Next I want to understand the residual 11% of target initial states where F2 at the physical value (3.6 cm) still closes above the top. If those are episodes where the training-geometry baseline also closes shallow, F2 is simply reproducing training behaviour. If they are episodes that close deep in training, something F2 does not compensate, such as a delayed approach from the home pose, is responsible. I will also test the combination of F2 (3.6 cm) with a small gripper reluctance (F1 −0.3) and F2 at 5 cm.

```python
d_trB=first_cross_debug(Worig,Oo,Oa,0.081)[:,1]
def fc_depth(tf=None,shift=0.0,geom='target',half=None):
    if geom=='target': r=surrogate2(Worig,Oo,Oa,5,170,0.8624+0.062 if half is None else 0.80+2*half,dz_milk=-0.0185 if half is None else (0.80+half)-0.8809,tf=tf,grip_shift=shift)
    else: r=surrogate2(Worig,Oo,Oa,5,170,TOP_TR,tf=tf,grip_shift=shift)
    return r
rB=fc_depth(); rF2=fc_depth(tf=lambda o:remap_h(o,0.036))
bad=np.where(rF2[:,1]<0.005)[0]
print('F2(.036) eps closing <0.5cm below top:',bad.tolist())
print(' their depth in TRAIN-geom baseline (width .0245 surrogate):',np.round(d_trB[bad],3).tolist() if False else np.round(surrogate2(Worig,Oo,Oa,5,170,TOP_TR)[bad,1],3).tolist())
print(' their target-geom baseline depth:',np.round(rB[bad,1],3).tolist(),' F2 depth',np.round(rF2[bad,1],3).tolist(),' F2 step',rF2[bad,0].tolist(),' base step',rB[bad,0].tolist())
for lab,kw in [('F2 .036 + F1 -0.3',dict(tf=lambda o:remap_h(o,0.036),shift=-0.3)),('F2 .036 + F1 -0.5',dict(tf=lambda o:remap_h(o,0.036),shift=-0.5)),('F2 .05',dict(tf=lambda o:remap_h(o,0.05))),('F2 .05 + F1 -0.3',dict(tf=lambda o:remap_h(o,0.05),shift=-0.3))]:
    summarize(fc_depth(**kw),lab+' | TARGET'); summarize(fc_depth(geom='train',**kw),lab+' | TRAIN')
open('/work/notes.md','a').write('''
- Full-episode surrogate (grasp attach/release) attempted runs 65-68: NOT valid post-grasp (train pred 27% vs rec 86%; carton orientation static, qacc model poor). Abandoned; use first-close surrogate + frame-level checks.
- F1 release check (open-loop integrated finger target on recorded post-lift commands): F1 -1.0 releases >5 steps early in 26% train eps; -1.5 in 52%. F2 (0.036/0.07): ~2%, median -1 step. => F2 safer post-grasp.
''')
```