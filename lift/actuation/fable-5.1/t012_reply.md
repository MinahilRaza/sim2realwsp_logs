HYPOTHESIS: the slower target arm (≈0.72× descent velocity, ≈0.5× acceleration) causes the policy to stop its descent and close the gripper about 1–2 cm higher than in training; the arm-stop decision (a[1], a[3]) is driven by state features that differ in the target during descent (velocity/posture), not by the near-zero velocities present at the actual close instant.

The stop-time detector failed for some episodes (no run of a[1]>0.9 right before the drop), so I relax the criterion (mean of the previous 5 steps > 0.7) and print the detected times before running the field-swap attribution at the target's stop point. The attribution outcome I expect: swapping joint_vel (and/or joint_acc) with training-like descending values should push a[1]/a[3] back towards +1 if the stop decision is velocity-conditioned; if instead joint_pos/eef_pos swaps do it, the policy stops based on posture and the slow arm altered the posture path.

```python
def stop_time(d,i):
    a=d['actions'][i,:,1]
    for t in range(45,499):
        if a[t]<0.5 and a[t-5:t].mean()>0.7: return t
    return -1
print('stop times target', [stop_time(tg,i) for i in range(20)])
print('stop times train ', [stop_time(tr,i) for i in range(20)])
rows=[]
for i in range(20):
    ts=stop_time(tg,i); tst=stop_time(tr,i)
    if ts<0 or tst<0: continue
    o=tg['obs'][i]; ot=tr['obs'][i]
    tt=min(range(40,tst+5), key=lambda t: np.linalg.norm(ot[t,7:10]-o[ts,7:10]))
    base=policy_act(W,o[ts:ts+1])[0]; trm=policy_act(W,ot[tt:tt+1])[0]
    r=[i,ts,o[ts,9],tst,ot[tst,9],tt,base[1],base[3],trm[1],trm[3]]
    for f in fields:
        oc=o[ts].copy(); oc[OBS_FIELDS[f]]=ot[tt,OBS_FIELDS[f]]
        ac=policy_act(W,oc[None])[0]; r+= [ac[1],ac[3]]
    rows.append(r)
cols=['ep','ts','g2cz_tg','tst','g2cz_tr','tt','a1','a3','a1_tr','a3_tr']+[f'{f[:7]}_{k}' for f in fields for k in ('a1','a3')]
df=pd.DataFrame(rows,columns=cols)
pd.set_option('display.width',300)
print(df.round(2).to_string())
print(df.mean().round(3))
```