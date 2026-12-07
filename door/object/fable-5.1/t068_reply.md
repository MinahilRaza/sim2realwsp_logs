HYPOTHESIS: The target handle resists turning so at contact it does not yield under the descending gripper; the fingers (~3.3 cm open) land on top of the ~6.8 cm-wide handle instead of straddling it, the policy then issues sign-neutral a7 so the fingers never admit the handle, and the eef — pushing on top of a resisting handle — is shoved toward the robot and slides off before the latch releases.

H4 makes a7 = −1 throughout the contact window in all 20 target and 20 training episodes (originally ≈−0.1, p(a7<0)≈0.57), so the fingers will be fully open (8 cm gap) when the eef meets the handle, which restores the training contact geometry (handle between the pads) regardless of whether the handle yields. Side effects so far: a7 unchanged before t=25 and when the door is open; only the pre-contact window t=25–40 shifts a little (p(a7<0) 0.53→0.72). Now I check robustness across all 100 training and 20 target initial conditions (per-episode a7 under H4 in approach, near-handle and open phases, min/max over episodes) and estimate the perception side-effect of fingers opening ~5 steps earlier on the arm actions during the final approach (replace the finger inputs by their values 5 steps later and measure the arm action change). Small per-episode variability and a small arm-action change would support submitting H4.

```python
def per_episode_a7(Wx,O):
    a=policy_act(Wx,O.reshape(-1,64))[:,7].reshape(O.shape[0],-1); Dd=np.linalg.norm(O[...,10:13],axis=-1)
    rows=[]
    for e in range(O.shape[0]):
        far=(Dd[e]>0.10)&(O[e,:,6]<0.3); near=(Dd[e]<0.06)&(O[e,:,6]<0.3)&(O[e,:,13]<1.3); op=O[e,:,6]>=0.3
        rows.append([a[e,far].mean() if far.any() else np.nan, (a[e,near]<0).mean() if near.any() else np.nan, a[e,op].mean() if op.any() else np.nan])
    return np.array(rows)
for name,O in (('TRAIN(100)',Otr),('TARGET(20)',Otg)):
    r0=per_episode_a7(W,O); r1=per_episode_a7(WH,O)
    print(name,'per-episode: far mean a7 orig/H4 [min..max]: [%.2f..%.2f]/[%.2f..%.2f] | near p(a7<0) orig/H4 [min..max]: [%.2f..%.2f]/[%.2f..%.2f] | open mean a7 [%.2f..%.2f]/[%.2f..%.2f]'%(
        np.nanmin(r0[:,0]),np.nanmax(r0[:,0]),np.nanmin(r1[:,0]),np.nanmax(r1[:,0]),np.nanmin(r0[:,1]),np.nanmax(r0[:,1]),np.nanmin(r1[:,1]),np.nanmax(r1[:,1]),np.nanmin(r0[:,2]),np.nanmax(r0[:,2]),np.nanmin(r1[:,2]),np.nanmax(r1[:,2])))
    print('   near p(a7<0) H4 percentiles 5/50:', np.nanpercentile(r1[:,1],[5,50]).round(2))
# perception side effect of earlier finger opening during final approach (t=30..50): shift finger inputs 5 steps earlier
X=Otr[:,30:50].copy(); Xs=X.copy(); Xs[:,:,60:64]=Otr[:,35:55,60:64]
dA=np.abs(policy_act(W,Xs.reshape(-1,64))[:,:7]-policy_act(W,X.reshape(-1,64))[:,:7])
print('arm action change if fingers open 5 steps earlier (t=30..50): mean %.3f, 95th pct %.3f ; reference: mean |action| there %.2f'%(dA.mean(), np.percentile(dA,95), np.abs(Atr[:,30:50,:7]).mean()))
Xs2=X.copy(); Xs2[:,:,60:64]=Otr[:,40:60,60:64]
dA2=np.abs(policy_act(W,Xs2.reshape(-1,64))[:,:7]-policy_act(W,X.reshape(-1,64))[:,:7]); print('...10 steps earlier: mean %.3f, 95th %.3f'%(dA2.mean(),np.percentile(dA2,95)))
```