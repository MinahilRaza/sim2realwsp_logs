HYPOTHESIS: the slower target arm (≈0.72× descent velocity, ≈0.5× acceleration) causes the policy to stop its descent and close the gripper about 1–2 cm higher than in training; the arm-stop decision (a[1], a[3]) is driven by state features that differ in the target during descent (velocity/posture), not by the near-zero velocities present at the actual close instant.

Scaling the velocity reading changes a[7] only slightly at the recorded close states because the arm has already stopped there (velocities ≈0); the earlier swap experiment replaced these with the training's still-descending velocities, which is why it flipped a[7]. So the upstream event is the stop command: in target ep 2 the policy cuts a[1] at g2c_z≈−0.023 while in training it keeps descending to ≈−0.007. I now trace the descent phase of all 20 matched pairs: plot a[1], a[3] against g2c_z for both environments and, at the target's stop point, swap each observation field with the training observation at the same g2c position to see which field makes a[1]/a[3] return to the training value (full descent command). Whichever field explains it is the pathway to edit.

```python
def stop_time(d,i):
    a=d['actions'][i,:,1]
    # first t>30 where a1 drops below 0.5 after being >0.9 for a while
    for t in range(40,499):
        if a[t]<0.5 and a[t-5:t].min()>0.9: return t
    return -1
rows=[]
for i in range(20):
    ts=stop_time(tg,i); tst=stop_time(tr,i)
    o=tg['obs'][i]; ot=tr['obs'][i]
    # matched train obs by nearest g2c vector during train approach
    tt=min(range(40,tst+5), key=lambda t: np.linalg.norm(ot[t,7:10]-o[ts,7:10]))
    base=policy_act(W,o[ts:ts+1])[0]; trm=policy_act(W,ot[tt:tt+1])[0]
    r=[ts,o[ts,9],tst,ot[tst,9],tt,base[1],base[3],trm[1],trm[3]]
    for f in fields:
        oc=o[ts].copy(); oc[OBS_FIELDS[f]]=ot[tt,OBS_FIELDS[f]]
        ac=policy_act(W,oc[None])[0]; r+= [ac[1],ac[3]]
    rows.append(r)
cols=['ts','g2cz_tg','tst','g2cz_tr','tt','a1','a3','a1_tr','a3_tr']+[f'{f[:8]}_{k}' for f in fields for k in ('a1','a3')]
df=pd.DataFrame(rows,columns=cols)
pd.set_option('display.width',250)
print(df.round(3).to_string())
print(df.mean().round(3))
```