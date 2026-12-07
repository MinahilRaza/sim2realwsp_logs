HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 67 shows that the hover risk is real and that misses are costly. In the target successes seeds 1, 5 and 6, the edit's predicted contact happens with the grip site about 2 cm above the handle (dz -0.019 to -0.021). Their recorded grasps sit at dz ≈ 0 or above, so those closes would probably miss. Retries rarely rescue an episode: only 1 of 5 target and 1 of 3 training episodes with a full close on nothing still succeeded.

The current F1g (0.55) helps the steep-ramp failures but may turn some hover successes into failures. The anticipation must not fire while the grip site is still well above the handle and descending slowly.

To find a feature that separates the two situations, I will compare, at F1g's new onset step, the vertical offset dz, the horizontal distance and the recent descent speed for normal-lead versus hover (lead > 10) training episodes. I will also look at dz at the original onset.

If normal episodes already sit near grasp height (dz above -0.012) at the new onset while hover episodes sit about 2 cm above, then a vertical-alignment gate, using a unit or input that encodes dz, separates them. If they overlap, a descent-speed signal is needed.

```python
rows=[]
for e in range(100):
    if on_g[e]<0 or base_tr['onset'][e]<0: continue
    tn=on_g[e]; to=base_tr['onset'][e]
    rows.append(dict(e=e, lead=lead[e], cls='hover' if lead[e]>10 else 'normal', dz_new=obs_tr[e,tn,15], dh_new=np.linalg.norm(obs_tr[e,tn,13:15]),
                     vz_new=np.mean(np.diff(obs_tr[e,max(tn-3,0):tn+1,56]))*1000, dz_orig=obs_tr[e,to,15], dh_orig=np.linalg.norm(obs_tr[e,to,13:15]),
                     dz_lowest=obs_tr[e,tm_tr[e],15] if tm_tr[e]>=0 else np.nan, succ=tr['success'][e]))
df=pd.DataFrame(rows)
print(df.groupby('cls')[['lead','dz_new','dh_new','vz_new','dz_orig','dh_orig','dz_lowest','succ']].median().round(3))
print(df.groupby('cls')[['dz_new']].quantile([0.1,0.9]).round(3).T)
for c in ['normal','hover']:
    d=df[df.cls==c]; print(c, 'frac dz_new < -0.012:', np.mean(d.dz_new<-0.012).round(2), '| frac vz_new < -1.5 mm/step:', np.mean(d.vz_new<-1.5).round(2))
```