HYPOTHESIS: The target gripper ramps about 3x slower, and the policy switches from descend-and-close to lift-and-carry based on a finger-width/velocity cue. That cue is reached in the target before the fingers actually contact the carton, so the policy lifts and carries too early and drags the carton over.

In training, intent switches sharply at grasp onset: dz goes from about -20 mm/step (descending) to +25 mm/step (lifting) and dy to +35 mm/step (toward the target bin) within 1-2 steps of contact, at a median width of ~0.047-0.049 m. So in training the policy waits until roughly contact. Next I'll make the same table for the target episodes, aligned on close onset, with width, intended dz/dy and the grasp flag. This shows at what width (and qvel) the target policy switches to lifting. If it switches at width ~0.06-0.065 while still closing at -0.02 m/s, that confirms a premature trigger and tells me which input (width or velocity) carries it.

```python
def table_target(e, t0, t1):
    rows=[]
    for t in range(t0,t1):
        o=O_tg[e,t]
        rows.append((t, round(W_tg[e,t],4), round(o[62]-o[63],4), round(IX_tg[e,t,2]*1000,1), round(IX_tg[e,t,1]*1000,1), round(IX_tg[e,t,0]*1000,1), round(A_tg[e,t,7],2), int(tg['phases'][e,t,1]), round(o[9],3), round(o[51]-o[9],3)))
    return pd.DataFrame(rows,columns=['t','w','wvel','dz','dy','dx','a7','grasp','milk_z','eef_above_milk'])
for e in [0,3]:
    print('seed',tg_seed[e]); print(table_target(e, otg_[e]-3, otg_[e]+26).to_string(index=False))
```