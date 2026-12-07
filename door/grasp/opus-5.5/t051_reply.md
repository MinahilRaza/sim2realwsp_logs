HYPOTHESIS: The weaker target gripper lets the lever pin finger 1 under the policy's sideways push, which starts while the gripper is only about half open. The same timing works with strong training fingers. The policy also reads aperture from finger 2 alone, so it cannot see the pinned finger.

The input sweep shows a stable mapping in all states. The lateral push is about +29..+39 mm when q2 reads fully open, +10..+27 at half-open (-0.020) and about 0 at -0.010, with the z push rising as the reading closes. Training opening states follow the same curve (+15 at half-open), so the policy deliberately starts its sideways advance before the gripper is fully open. Under A1, the policy in ep5 reads finger 1 at about 20 mm and still pushes +22, as it would in training at half-open. A1 corrects what the policy reads, but the push it then produces may still exceed what the weak finger can resist. To judge whether that matters, I will build a descriptive model of the recorded data (no weights involved). For states where finger 1 is still opening and the lever is beside it (local y > 0.02, d < 5 cm), I will bin the next-step finger-1 opening rate by the commanded lateral and z push, separately for train and target. If target finger 1 stalls (rate ≈ 0) above some lateral push but opens below it, I have a data-based force threshold for judging A1's +21 in ep5. If the stall does not depend on push, the relief must come from another variable.

```python
def opening_table(Ob, Ac, label):
    rows=[]
    for e in range(Ob.shape[0]):
        for t in range(25, 300):
            if ph_tr is None: pass
            q1_, q2_ = Ob[e,t,60], Ob[e,t,61]
            if q2_ > -0.030 or q1_ > 0.034: continue          # finger2 open (open command active), finger1 not yet open
            l,_ = to_local(Ob, e, t)
            if l[1] < 0.02 or np.linalg.norm(Ob[e,t,h2e]) > 0.05: continue
            c = cmd_local(Ob, Ac, e, t)*1000
            rows.append((e, t, c[1], c[2], 1000*(Ob[e,t+1,60]-q1_), 1000*q1_))
    df_ = pd.DataFrame(rows, columns=['ep','t','lat','z','dq1','q1'])
    df_['latbin'] = pd.cut(df_['lat'], [-100, 0, 10, 20, 30, 100])
    df_['zbin'] = pd.cut(df_['z'], [-100, -5, 5, 100])
    print(f'--- {label}: n={len(df_)} states in {df_.ep.nunique()} episodes')
    print(df_.groupby('latbin', observed=True)['dq1'].agg(['count','mean','median']).round(2).to_string())
    print(df_.groupby(['zbin'], observed=True)['dq1'].agg(['count','mean','median']).round(2).to_string())
    return df_
d_tr = opening_table(Otr, Atr, 'TRAIN'); d_tg = opening_table(Otg, Atg, 'TARGET')
```