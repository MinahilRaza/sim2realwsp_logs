HYPOTHESIS: The policy uses robot0's finger velocity as its "still closing, do not lift" signal; in the target environment robot0's gripper slews at half rate, so the signal is half as strong, robot0's arm lifts before the fingers have clamped handle0, giving a missed or misplaced grip that later slips or forces a slow re-grasp.

On arrival states from 96 training episodes (many more initial pot poses), the result generalizes: with target-rate fingers the unedited network commands +0.8 mm/step on average during closing (42% of states above +5), edit A(×2) gives -10.8 (15%), which matches the unedited network with training-rate fingers (-9.5, 15%) state by state (correlation 0.999, mean absolute difference 1.3 mm/step); after the fingers stop the command is identical in all variants (+17.3). So ×2 restores the trained gate across the pose distribution. The remaining 15% of states with a positive command during closing exist at the training rate as well; in target they persist longer because closing takes twice as long, so I want to know what they are. I will check which features distinguish them (robot1 already grasping/lifting, pot tilt, handle offset) to decide whether they are legitimate handle-following or a residual weakness that would justify extra margin.

```python
rows=[]
for e in range(100):
    f0=full0_tr[e]
    if f0<=0 or f0>150: continue
    lo=max(f0-12,0); tb=lo+int(np.argmin(obs_tr[e,lo:f0+3,56]))
    O,c,p,v = synth_seq(obs_tr[e,tb], 0.1, nsteps=28, c_start=-1.0, p_start=0.039)
    lA=lift_from_out(raw_out(variants['A2'],O))[0][6:14].mean()
    lO=lift_from_out(raw_out(W,O))[0][6:14].mean()
    lA3=lift_from_out(raw_out(variants['A3'],O))[0][6:14].mean()
    o=obs_tr[e,tb]
    rows.append(dict(ep=e, tb=tb, full0=f0, full1=full1_tr[e], tb_minus_full0=tb-f0, tb_minus_full1=tb-full1_tr[e] if full1_tr[e]>0 else np.nan, g1=int(ph_tr[e,tb,3]), c1=c1_tr[e,tb], tilt=tilt_tr[e,tb], potdz=(o[2]-obs_tr[e,0,2])*1000, d0x=o[13]*1000,d0y=o[14]*1000,d0z=o[15]*1000, jv0=np.abs(o[40:47]).max(), lift_orig=lO, lift_A2=lA, lift_A3=lA3, succ=int(tr['success'][e])))
df=pd.DataFrame(rows)
print(df[['tb_minus_full0','tb_minus_full1','g1','c1','tilt','potdz','d0x','d0y','d0z','jv0','lift_orig','lift_A2','lift_A3']].corr()[['lift_A2']].round(2).T.to_string())
hi=df[df.lift_A2>5]; lo_=df[df.lift_A2<=5]
print('n hi',len(hi),'n lo',len(lo_))
for c in ['tb_minus_full0','tb_minus_full1','g1','c1','tilt','potdz','d0z','jv0','succ']:
    print(f"{c:16s} hi {hi[c].mean():+7.2f}  lo {lo_[c].mean():+7.2f}")
print(hi[['ep','tb','full0','full1','g1','tilt','potdz','d0z','lift_orig','lift_A2','lift_A3','succ']].round(1).to_string())
```