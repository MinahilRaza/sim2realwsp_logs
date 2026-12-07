HYPOTHESIS: The y-offset idea is not supported as a standalone fix. Stalls occur only at y_cross ≥ 0.010, but several train episodes with larger y_cross (0.019–0.020, yaw about 30°) did not stall, so signed y at the |gz|<0.06 crossing does not decide a stall.

Stall counts under my stricter criterion (hand never within 2 cm of cube height before step 150) are 2/100 in train and 2/20 in target (episodes 2 and 18). So mode A costs about 8 percentage points of stall events, and fewer outright failures, since episode 18 recovered. Any y-shift would also leave a constant lateral bias during the 400-step hold, because the policy has no integral action. That is a real side-effect risk I cannot test offline.

Before investing more in mode A, I want the full picture of what fails in training too. If the training failures (9 of 100) are mostly hold-height marginal cases, then raising the hold margin helps in both environments and is the more valuable lever. I will list every training failure with its type: stall, no grasp, or low or collapsing hold. I will report final cube z, hold eef z, g2c z, and the fraction of the last 100 steps below 0.84.

```python
ftr = np.where(~tr['success'])[0]
print('train failures:', ftr)
rows=[]
for e in ftr:
    z=Otr[e,:,2]; ez=Otr[e,:,47]; gz=Otr[e,:,9]
    rows.append(dict(ep=e, stall=int(np.abs(gz[:150]).min()>0.02), first_lift=int(np.argmax(z>0.84)) if (z>0.84).any() else -1,
                     frac_lifted_last100=(z[-100:]>0.84).mean().round(2), z_final=z[-1].round(4), z_med_last100=np.median(z[-100:]).round(4),
                     ez_med_last100=np.median(ez[-100:]).round(4), g2cz_med=np.median(gz[-100:]).round(4), fw_last=(Otr[e,-1,56]-Otr[e,-1,57]).round(4),
                     zrest=Otr[e,0,2].round(4), ret=tr['episode_return'][e].round(0)))
print(pd.DataFrame(rows).to_string())
# hold statistics: success episodes train vs target
def hold_stats(O, succ_mask):
    z=O[:,-100:,2]; ez=O[:,-100:,47]; gz=O[:,-100:,9]
    return dict(n=int(succ_mask.sum()), z_med=np.median(z[succ_mask]).round(4), z_p10=np.percentile(z[succ_mask],10).round(4),
                frac_below_0845=(z[succ_mask]<0.845).mean().round(3), frac_below_084=(z[succ_mask]<0.84).mean().round(3),
                ez_med=np.median(ez[succ_mask]).round(4), g2cz_med=np.median(gz[succ_mask]).round(4))
print('train succ', hold_stats(Otr, tr['success'].astype(bool)))
print('target succ', hold_stats(Otg, tg['success'].astype(bool)))
print('target ALL ', hold_stats(Otg, np.ones(20,bool)))
```