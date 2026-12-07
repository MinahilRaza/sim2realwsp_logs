HYPOTHESIS: The target gripper's fingers are weak and slow (force-limited, about 0.05 m/s). The policy starts opening while the hand is still about 1–2 cm short of the handle along its sliding direction (handle at local x ≈ -0.01 to -0.03), so finger 1 opens onto the lever. A strong finger nudges the lever (handle angle +0.05 to 0.15 rad) and slips past; the weak target finger is blocked, and contact friction pins the hand.

The escapes point to a geometric condition. Target episode 7 freed itself only when the hand drifted to local x ≈ 0 to +0.001 with a slightly larger local z. Finger 1 then opened freely at the 0.05 m/s cap with no change in handle angle, and the handle slid into the gap. Episode 16 behaved the same way (stuck at x = -0.009, freed at x = -0.003 to +0.001). The training hovers 34, 49 and 78 stayed at x ≈ -0.005 to -0.009 for good. So the finger is blocked by the lever when the hand hasn't advanced quite far enough in local x before the fingers open. I'll test this as a quantitative rule over all 120 episodes: record the handle's local x and z at the moment the unobstructed finger 2 passes 0.01 opening, and compare finger-1 lag and outcome. A clean boundary in local x near -0.01, with jams on the short side, would show that the timing of opening relative to the hand's arrival is what matters. That would argue for an edit that makes the policy delay or slow opening until it has arrived, or arrive faster, rather than open earlier.

```python
def pass_table(Ob,Ac,ids,succ):
    rows=[]
    for i in ids:
        q1=Ob[i,:,60]; q2=-Ob[i,:,61]
        cand=[t for t in range(20,300) if q2[t]>0.01 and q2[t-1]<=0.01]
        if not cand: rows.append((i,-1,np.nan,np.nan,np.nan,np.nan,bool(succ[i]))); continue
        t=cand[0]; l,_=to_local(Ob,i,t)
        lag=(q2[t:t+30]-q1[t:t+30]).max()
        rows.append((i,t,round(l[0],3),round(l[1],3),round(l[2],3),round(lag,3),bool(succ[i])))
    return pd.DataFrame(rows,columns=['ep','t','lx','ly','lz','lag','succ'])
pt_tr=pass_table(O,A,range(100),tr['success']); pt_tg=pass_table(Ot,At,range(20),tg['success'])
pt_tr['env']='train'; pt_tg['env']='target'
pt=pd.concat([pt_tr,pt_tg])
pt['jam']=pt.lag>0.008
for env in ['train','target']:
    p=pt[pt.env==env]
    print(env, 'lx quantiles jam:', np.round(p[p.jam].lx.values,3), ' no-jam lx pct 5/50/95', np.percentile(p[~p.jam].lx.dropna(),[5,50,95]).round(3))
    print('   lz jam', np.round(p[p.jam].lz.values,3), ' no-jam lz pct', np.percentile(p[~p.jam].lz.dropna(),[5,50,95]).round(3))
    print('   ly jam', np.round(p[p.jam].ly.values,3), ' no-jam ly pct', np.percentile(p[~p.jam].ly.dropna(),[5,50,95]).round(3))
print(pt_tg.to_string())
```