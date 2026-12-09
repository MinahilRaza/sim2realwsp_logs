HYPOTHESIS: An observation-side shift may be at work. The mocap box orientation carries a constant tilt of about 5° (even at rest), which would enter the policy through box_rot's vertical components (z-row and z-column), where the training values are nearly exactly 0/1 because the training box stays upright. A small tilt could then be many training standard deviations out of distribution and distort the actions, alongside the clipped, delayed base commands.

The box keeps rotating while the forearm is not near (23-43% of non-near steps vs 8% in training) and drifts 1-13° after contact ends (vs 0.4°). Yet the box yaw rates when rotating match training. That made me look again at how the box enters the observation. The mocap quaternion shows a steady 4-6° tilt even when the box is untouched, so either the markers are mounted off-axis or the frame is offset. Either way the policy's box_rot input would carry it. Next I'll compare the distribution of all nine box_rot entries, and of ee_to_box z, between training and target, in units of the training standard deviation. Large z-coupling entries (about 0.08-0.1) in the target where training is about 0 with tiny sd would make this an input-side cause, to be tested with counterfactual passes. Matching distributions would rule it out.

```python
br_tr=tr_obs[:,22:31]; br_tg=tg_obs[:,22:31]
names=['R00','R01','R02','R10','R11','R12','R20','R21','R22']
df=pd.DataFrame({'train_med':np.median(br_tr,0),'train_sd':br_tr.std(0),'train_p1':np.percentile(br_tr,1,0),'train_p99':np.percentile(br_tr,99,0),
                 'tgt_med':np.median(br_tg,0),'tgt_p10':np.percentile(br_tg,10,0),'tgt_p90':np.percentile(br_tg,90,0)},index=names)
df['shift_in_sd']=(df.tgt_med-df.train_med)/df.train_sd
print(df.round(4).to_string())
for nm,sl in [('ee_to_box',slice(19,22)),('goal_rel',slice(31,34))]:
    print(nm,'train med',np.round(np.median(tr_obs[:,sl],0),3),'sd',np.round(tr_obs[:,sl].std(0),3),'| target med',np.round(np.median(tg_obs[:,sl],0),3))
# per-rollout tilt components magnitude
print('target |R20|,|R21| med per rollout', [round(float(np.median(np.hypot(G['obs'][k,:len(P[k]),28],G['obs'][k,:len(P[k]),29]))),3) for k in range(16)])
```