HYPOTHESIS: The target gripper's command ramp is ~3.05x slower. The policy reads finger velocity, distributed over many first-layer units, as its contact sensor and lifts when the fingers seem to stop, so it lifts before contact. Separately, the ~13-step longer release dead time shifts where the carton is dropped.

The "closing → descend" signal is spread over ~250 first-layer units, the largest contributing only ~1 mm/step each, so there is no small set of units to edit. The input-level recalibration of gripper_qvel (fix A) is the natural, distributed way to change how the network reads finger speed. Before refining it, I want to size the release problem independently of the grasp. For each training release I'll estimate where the carton would have dropped if opening had come 13 steps later, using the hand's recorded path plus the carton's in-hand offset, and count how often that falls outside the compartment. I'll also check whether fix A removes the a7 dithering in target seed 3. A high predicted out-of-compartment rate would mean the release also needs a fix.

```python
def would_be_drop(O,P,rel_df,extra):
    res=[]
    for _,r in rel_df.iterrows():
        e,op=int(r.e),r.open_step
        if op is None or np.isnan(op): continue
        op=int(op); t2=min(op+extra,499)
        off=O[e,op,7:10]-O[e,op,49:52]       # carton offset from hand at opening
        drop=O[e,t2,49:52]+off
        inside=(-0.095<=drop[0]<=0.10) and (0.035<=drop[1]<=0.28)
        res.append((e,op,drop.round(3),inside))
    return pd.DataFrame(res,columns=['e','open','drop_xyz','inside'])
for extra in [0,5,10,13,16]:
    d=would_be_drop(O_tr,tr['phases'],rtr,extra)
    print('extra delay',extra,'steps: fraction inside compartment', d.inside.mean().round(3), 'n',len(d))
d13=would_be_drop(O_tr,tr['phases'],rtr,13); dx=np.stack(d13.drop_xyz.values)
print('drop xy at +13: median',np.median(dx[:,:2],0).round(3),'p5',np.percentile(dx[:,:2],5,0).round(3),'p95',np.percentile(dx[:,:2],95,0).round(3))
# seed 3 a7 under fix A
e=3
for t in range(104,126):
    o=O_tg[e,t][None]; print(t, 'w %.4f'%W_tg[e,t], 'a7 orig %.2f  A %.2f'%(policy_act(W_orig,o)[0,7], policy_act(WA,o)[0,7]))
```