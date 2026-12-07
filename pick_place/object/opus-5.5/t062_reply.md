HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's approach is tuned to the training carton's top (close cued mainly by arm deceleration and finger feedback, weakly by relative height), so in about half of the target initial states the fingers first close above the shorter carton's top and miss.

The surrogate started from training initial states in target geometry reproduces the target-obs surrogate almost exactly (18 of 20 seeds within 2 mm). Across all 100 initial states it predicts that only 34% of first closes happen at least 1.5 cm below the target carton's top, and 48% above it. In training geometry the share is 83% with 1% above the top, matching the training grasp rate of about 90%. This quantifies the failure cause. Now I will compare candidate fixes closed-loop in both geometries:
- F1: a negative shift of the gripper output (−0.3 to −1.5), i.e. less eagerness to close.
- F2: the perceived hand-height remap (+3.6, +5, +7 cm).
- F3: the top-aligned carton perception (centre seen 1.9 cm lower).
A good candidate should raise the target share of first closes at least 1.5 cm below the top toward training's 83% without pushing training-geometry closes far below the 16 cm carton's centre or delaying them so much that no grasp happens.

```python
cands=[('F1 grip shift -0.3',dict(grip_shift=-0.3)),('F1 grip shift -0.6',dict(grip_shift=-0.6)),('F1 grip shift -1.0',dict(grip_shift=-1.0)),('F1 grip shift -1.5',dict(grip_shift=-1.5)),
       ('F2 remap dzh 0.036',dict(tf=lambda o:remap_h(o,0.036))),('F2 remap dzh 0.07',dict(tf=lambda o:remap_h(o,0.07))),
       ('F3 milk perceived -1.9cm',dict(tf=lambda o:remap_h(o,0.0,dzm=-0.019,parts=('m',)))),('F3x milk perceived -4cm',dict(tf=lambda o:remap_h(o,0.0,dzm=-0.04,parts=('m',))))]
for lab,kw in cands:
    summarize(surrogate2(Worig,Oo,Oa,5,170,TOP_TG,dz_milk=-0.0185,**kw),lab+' | TARGET')
    summarize(surrogate2(Worig,Oo,Oa,5,170,TOP_TR,**kw),lab+' | TRAIN')
```