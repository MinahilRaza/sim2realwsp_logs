HYPOTHESIS: In the target environment robot0's gripper set-point slews at half rate (0.1 instead of 0.2 per step); the arms begin the lift on the training schedule while robot0's fingers are still closing, so handle0 is clamped late and badly (or missed), the pot tilts/slips, and robot0 then re-opens to re-grasp and drops it.

The table shows that in target the full-close command for robot0 arrives 5-16 steps later than in the training twin (full0: e.g. 35→51, 34→45, 34→48), while the pot starts rising at essentially the same step (lift5mm 43 vs 43, 40 vs 42, 39 vs 40). In the target failures robot0's gripper ends fully re-opened (c0min_after = -1, gap ~72-80 mm) and grasp0 holds for only 0-40% of the time after step 100; in the successes the hold persists. So the failure is "lift proceeds without waiting for robot0's slower fingers", followed by a lost grasp. Next I need to find what gates the lift inside the network. First I will characterise the lift in action space: mean arm actions in the approach, closing, lifting and holding windows in training, and the eef heights relative to finger closure in both environments, so I can define a "lift direction" to test counterfactually.

```python
# characterize when eef z starts rising relative to c0 and finger gap, both envs
def first_true(x): 
    return int(np.argmax(x)) if x.any() else -1
rows=[]
for e in range(20):
    s=seeds[e]
    for env,O,A,c0,c1,idx in [('train',obs_tr,act_tr,c0_tr,c1_tr,s),('target',obs_tg,act_tg,c0_tg,c1_tg,e)]:
        z0=O[idx,:,56]; z1=O[idx,:,106]; gap0=(O[idx,:,65]-O[idx,:,66])*1000; gap1=(O[idx,:,115]-O[idx,:,116])*1000
        # min eef z in first 100 steps and the step when it rises 5 mm above its minimum after that
        tmin0=int(np.argmin(z0[:120])); rise0=first_true(z0[tmin0:]>z0[tmin0]+0.005)+tmin0
        tmin1=int(np.argmin(z1[:120])); rise1=first_true(z1[tmin1:]>z1[tmin1]+0.005)+tmin1
        closestart0=first_true(c0[idx]>-0.95); closestart1=first_true(c1[idx]>-0.95)
        rows.append(dict(seed=s,env=env,cs0=closestart0,full0=first_true(c0[idx]>=0.999),cs1=closestart1,full1=first_true(c1[idx]>=0.999),rise0=rise0,rise1=rise1,gap0_at_rise0=round(gap0[rise0],1),c0_at_rise0=round(c0[idx,rise0-1],1),gap1_at_rise1=round(gap1[rise1],1),c1_at_rise1=round(c1[idx,rise1-1],1), dz_at_rise=round((O[idx,rise0,9]-O[idx,rise0,56])*1000,1)))
d=pd.DataFrame(rows); print(d.to_string())
```