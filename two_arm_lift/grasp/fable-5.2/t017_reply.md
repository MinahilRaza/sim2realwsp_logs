HYPOTHESIS: The policy uses robot0's finger velocity as its "still closing, do not lift" signal; in the target environment robot0's gripper slews at half rate, so the signal is half as strong, robot0's arm lifts before the fingers have clamped handle0, giving a missed or misplaced grip that later slips.

The synthetic frozen-arm test gives a clean result over 20 "hand has arrived" states: with training-rate fingers the unedited network holds the lift command at about -4 mm/step while the fingers move (20-25% of states above +5) and jumps to +22 when they stop; with target-rate fingers it sits at +6 to +12 during the whole closing (65-85% of states above +5), i.e. it lifts early; reading the finger velocity ×2 returns it to -7…-3 (10-25% above +5), matching the training-rate behaviour, and ×3 gives -16 (0-5%). The gripper action itself is unaffected (0.8-1.0 throughout). So the physically calibrated ×2 input rescale restores the training gate. I now want to see the per-state spread (which states still lift during closing under ×2 and by how much) and then inspect how the first layer encodes the finger velocity (which hidden units carry it, whether they saturate), to decide between the plain ×2 column rescale and alternatives.

```python
rows=[]
for e in range(20):
    f0=full0_tg[e]
    lo=max(f0-20,0); tb=lo+int(np.argmin(obs_tg[e,lo:f0+1,56]))
    r=dict(seed=seeds[e], tb=tb, c1=c1_tg[e,tb], g1=int(ph_tg[e,tb,3]), tilt=round(tilt_tg[e,tb],1))
    for speed,s in [(0.2,1),(0.1,1),(0.1,2),(0.1,3)]:
        O,c,p,v = synth_seq(obs_tg[e,tb], speed, nsteps=28, c_start=-1.0, p_start=0.039)
        l=lift_from_out(raw_out(W,with_scale(O,s)))[0]
        mid = l[4:8].mean() if speed==0.2 else l[6:14].mean()
        r[f'sp{speed}_x{s}_closing']=round(float(mid),1)
    r['after_stop']=round(float(l[-1]),1)
    rows.append(r)
print(pd.DataFrame(rows).to_string())
# first-layer encoding of qvel0
W0=W['W0']; sd=np.sqrt(NORM['obs_var']+NORM['epsilon']); mu=NORM['obs_mean']
print('clip_obs',NORM['clip_obs'],'qvel0 mean',mu[67:69],'std',sd[67:69],'qpos0 mean',mu[65:67],'std',sd[65:67])
print('qvel1 mean',mu[117:119],'std',sd[117:119])
colnorm=np.linalg.norm(W0,axis=0)
print('col norms: qvel0',colnorm[67:69],'qvel1',colnorm[117:119],'qpos0',colnorm[65:67],'median col norm',np.median(colnorm))
```