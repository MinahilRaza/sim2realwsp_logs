HYPOTHESIS: The policy uses robot0's finger velocity as its "fingers still travelling" signal, which keeps the hand in its approach motion during closing and releases the lift when the fingers stop; in the target environment robot0's gripper slews at half rate (the only change found), so this signal is half as strong, the hand starts lifting before the fingers have clamped handle0, and the grasp is missed or misplaced.

Edit A (×2 on the two finger-velocity columns of W0, plus the bias term) is saved and the checks reproduce through the stored weights: on target hovering-and-closing states the lift command goes from -1.1 (37% positive) to -12.0 (10%), the training level of -12.2 (8%); with fingers stopped on the handle it is unchanged (+11.6); on 96 arrival states with target-rate fingers it goes from +0.8 to -10.8, equal to the reference -9.5. One weakness of a velocity-based gate remains to be checked: if robot0's close command pauses midway (the gripper output dithering in sign, as in target seed 2 where the command hovered at -0.3 for six steps), the fingers stop with the hand open and the gate would release. I will count sign reversals of robot0's gripper action during the first closing in training versus target, and test on the recorded target states whether those reversals persist under the saved edit or were a by-product of the hand already leaving position.

```python
We=current_weights()
raw_tg_new=raw_all(We,obs_tg); raw_tr_new=raw_all(We,obs_tr)
def closing_flips(raw, cs, full0):
    out=[]
    for e in range(raw.shape[0]):
        a,b=cs[e],full0[e]
        if a<=0 or b<=a or b>200: out.append((np.nan,np.nan,np.nan)); continue
        s=raw[e,a:b,7]
        out.append((b-a, int((s<0).sum()), float(s.min())))
    return np.array(out)
cf_tr=closing_flips(raw_tr,cs_tr,full0_tr); cf_tg=closing_flips(raw_tg,cs_tg,full0_tg)
print('TRAIN first closing: median duration',np.nanmedian(cf_tr[:,0]),' mean #open-steps (a7<0) within closing',np.nanmean(cf_tr[:,1]).round(2),' frac episodes with >=1',np.nanmean(cf_tr[:,1]>0).round(2), ' >=3:', np.nanmean(cf_tr[:,1]>=3).round(2))
print('TARGET first closing: median duration',np.nanmedian(cf_tg[:,0]),' mean #open-steps within closing',np.nanmean(cf_tg[:,1]).round(2),' frac episodes with >=1',np.nanmean(cf_tg[:,1]>0).round(2), ' >=3:', np.nanmean(cf_tg[:,1]>=3).round(2))
print('target per-episode (seed: duration, #open steps):',[(int(seeds[e]),int(cf_tg[e,0]),int(cf_tg[e,1])) for e in range(20) if not np.isnan(cf_tg[e,0])])
# for each open-step during target closing: state description and the edited policy's a7 on the same obs
rows=[]
for e in range(20):
    a,b=cs_tg[e],full0_tg[e]
    if a<=0 or b<=a or b>200: continue
    zmin=obs_tg[e,a:b+1,56].min()
    for t in range(a,b):
        if raw_tg[e,t,7]<0:
            rows.append(dict(seed=int(seeds[e]),t=t,c0=round(float(c0_tg[e,t-1]),1),a7_orig=round(float(raw_tg[e,t,7]),2),a7_edit=round(float(raw_tg_new[e,t,7]),2),rise_mm=round(float((obs_tg[e,t,56]-zmin)*1000),1),d0z=round(float(obs_tg[e,t,15]*1000),1),d0xy=round(float(np.linalg.norm(obs_tg[e,t,13:15])*1000),1),qvel=round(float(obs_tg[e,t,67]*1000),0),lift0_orig=round(float(l0_tg[e,t]*1000),0),g1=int(ph_tg[e,t,3]),tilt=round(float(tilt_tg[e,t]),1)))
do=pd.DataFrame(rows); print(do.to_string())
```