HYPOTHESIS: The target gripper's command ramp is ~3x slower. The policy starts moving the carton (lift/carry) at the same step as in training, ~10-15 steps after close onset, when the fingers are still at 0.045-0.069 m instead of the ~0.04-0.045 squeeze width, so most target grasps never register.

The per-episode summary shows the carton starts moving at almost the same step in both environments (e.g. seed 0: 86 vs 83; seed 3: 106 vs 114; seed 18: 90 vs 88). At that moment the target fingers are wider: in 8 of 10 failures no two-pad grasp ever registers, and in 2 the carton is grasped weakly and later dropped. Successes are cases where the fingers happened to be near closed when the carton moved (width at move ≈0.039-0.047 in seeds 6, 11, 13, 14). So the arm's lift timing must be set relative to finger closure, or the closing must start earlier. To see which inputs the network uses to time the close command and the lift, I'll do counterfactual input-group swaps in training episodes. At the close onset and at the lift onset I'll replace each input group with its value from 5 steps earlier and record how much a7 and the intended lift/carry change. The group whose swap undoes the switch is the trigger.

```python
groups = {k:v for k,v in F.items()}
def attribution(O, e, t, back, target='lift'):
    o=O[e,t].copy(); o_prev=O[e,t-back]
    base_d, base_a7 = intent_of(o[None])
    res={}
    for k,v in groups.items():
        oo=o.copy(); oo[v]=o_prev[v]
        d,a7=intent_of(oo[None])
        res[k]=(round(d[0,1]-base_d[0,1],1), round(d[0,2]-base_d[0,2],1), round(a7[0]-base_a7[0],2))
    return base_d[0].round(1), base_a7[0].round(2), res
# Training episodes: lift onset steps from dtr
for e in [0,3,7,11,12]:
    lo=int(dtr.loc[e,'lift_on']) if not np.isnan(dtr.loc[e,'lift_on']) else None
    if lo is None: continue
    bd,ba,res=attribution(O_tr,e,lo,4)
    print('train ep',e,'lift_on',lo,'base dx,dy,dz',bd,'a7',ba)
    print('   swap->(d_dy,d_dz,d_a7):', {k:v for k,v in res.items() if abs(v[0])>8 or abs(v[1])>5 or abs(v[2])>0.3})
```