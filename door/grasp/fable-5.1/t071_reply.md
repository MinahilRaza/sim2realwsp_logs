HYPOTHESIS: the target has lower friction at the lever/gripper interface (turn and pull speeds and arm tracking are unchanged, but the hand slides along the lever and the lever slides within the fingers), which (i) pushes finger 1 to its limit during the pull (slip, door not held) and (ii) makes the hand slide below the lever into the policy's known "stuck below handle, fingers fully open" failure attractor (6% in training, ~10% in target).

All six training failures share one mode: hand stalled 1.5–2 cm below the handle site, both fingers fully open, policy commanding open and pushing into the door — the same signature as target eps 5/14, so the target makes an existing attractor more frequent rather than creating a new one. I'll now measure how the approach ends (hand height dz relative to the handle at first contact, finger opening at contact, and the subsequent minimum of dz during the turn) in training successes, training failures and target episodes, to see whether the target systematically lands/slides lower on the lever — the precursor of the stuck mode — and whether earlier/firmer clamping in the turn phase (fingers around the lever) is associated with avoiding it in the training data.

```python
def approach_stats(O,A):
    rows=[]
    for e in range(O.shape[0]):
        d=np.linalg.norm(O[e,:,10:13],axis=1); hq=O[e,:,13]
        tc=int(np.argmax(d<0.03)) if (d<0.03).any() else int(np.argmin(d))
        seg=slice(tc,min(tc+60,500))
        rows.append((e,tc,O[e,tc,12],O[e,seg,12].max(),O[e,seg,60].mean(),-O[e,seg,61].mean(),(A[e,seg,7]>0).mean(),np.abs(hq[seg]).max()))
    return pd.DataFrame(rows,columns=['ep','t_contact','dz_contact','dz_max60','f1_60','f2_60','frac_close_60','hq_60'])
AS1=approach_stats(tr['obs'],tr['actions']); AS2=approach_stats(tg['obs'],tg['actions'])
AS1['succ']=tr['success']; AS2['succ']=tg['success']
print("TRAIN success:\n",AS1[AS1.succ==1].describe().loc[['mean','std']].round(4))
print("TRAIN fail:\n",AS1[AS1.succ==0].round(3).to_string())
print("TARGET:\n",AS2.describe().loc[['mean','std']].round(4))
print(AS2.round(3).to_string())
```