HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 64 refutes the unit-17 gate as a replacement for F1g. It does remove the hover leads (median 0). But unit 17 falls during the final deceleration of many normal approaches, so 25% of normal episodes get no lead at all and late contacts return to 32-37%. Late contact is the documented failure mechanism, while early contact is the speculative risk, so F1g remains better on every timing proxy (late 4%, closed by lift 92%).

Two compromises remain to compare against F1g at 0.5:
- F1g with lower amplitudes (0.35 to 0.6);
- an additive mix: a smaller F1g open-gate term plus a G17 approach term, so hover gets less offset than active approach.

For each I report leads in hover and normal episodes, closed by lift, early/late contacts, the vertical offset of the early contacts, retry and hold opens, and the per-seed lag against the training twin. I will keep F1g 0.5 unless a variant cuts early contacts substantially without raising late ones above about 5%.

```python
def combo_edit(a_open, b_appr):
    W={k:v.copy() for k,v in W_orig.items()}
    if a_open>0:
        Wa,_=gated_edit2([202,31],[1,1],amp=a_open); W['W2'][7]+=Wa['W2'][7]-W_orig['W2'][7]; W['b2'][7]+=Wa['b2'][7]-W_orig['b2'][7]
    if b_appr>0:
        Wb,_=unit_gate_edit([17],b_appr); W['W2'][7]+=Wb['W2'][7]-W_orig['W2'][7]; W['b2'][7]+=Wb['b2'][7]-W_orig['b2'][7]
    return W
def early_dz(W):
    gs=sim_gripper(W,obs_tr,0.111,0.263)[0]; tc=first_below(gs,0.025,5); ok=(tc>=0)&(tm_tr>=0); idx=np.where(ok)[0]
    h=obs_tr[idx,tc[ok],56]-ezmin_tr[ok]; dt=tc[ok]-tm_tr[ok]; e_=(dt<0)&(h>0.005)
    dz=obs_tr[idx,tc[ok],15]; return np.percentile(dz[e_],[10,50]) if e_.sum()>2 else [np.nan,np.nan]
rows=[]
for a in [0.35,0.4,0.5,0.6]:
    W=combo_edit(a,0); r=evaluate(W,f'F1g amp {a}'); r['early_dz_p10']=early_dz(W)[0]; rows.append(r)
for a,b in [(0.3,0.2),(0.3,0.3),(0.4,0.2),(0.35,0.35)]:
    W=combo_edit(a,b); r=evaluate(W,f'F1g {a} + G17 {b}'); r['early_dz_p10']=early_dz(W)[0]; rows.append(r)
print(pd.DataFrame(rows).round(3).to_string())
```