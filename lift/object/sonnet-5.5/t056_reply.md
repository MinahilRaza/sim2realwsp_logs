HYPOTHESIS: The gate dip in target hold is diffuse and mostly a consequence of the sag. The cube sits 10 mm lower and 16 mm further out in x, and the wrist angle differs. It is not one miscalibrated input. So there is no clean input fix for unit 125. Its worst target hold step still has g ≈ 0.1, which gives (1+g)/2 ≈ 0.55 of d, or ≈ 0.83× the physical weight compensation, because d carries a deliberate 1.5× margin. E2 therefore still compensates the weight at every recorded hold step, and the gate improves as the hold rises, since pre1[125] has +22.7 per m of cube z.

Still, a cleaner gate would make the edit more robust to episodes unlike my 20. I will rank all 256 layer-1 units by how well they separate hold from approach in both environments, using pre-activation margins: the 5th percentile in hold and the 95th percentile in approach. If a unit has a much larger margin than 125 on target data, I will consider swapping the gate or averaging two units. If not, I keep 125.

```python
def gate_margins(W):
    out={}
    res=[]
    for nm,O,A,fc in (('train',Otr,Atr,fc_tr),('target',Otg,Atg,fc_tg)):
        P=policy_forward(W,O.reshape(-1,60))[3].reshape(O.shape[:2]+(256,))
        ap=np.zeros(O.shape[:2],bool); hd=np.zeros(O.shape[:2],bool)
        for e in range(O.shape[0]):
            ap[e,5:max(fc[e]-10,6)]=True; hd[e,fc[e]+25:]=True
        hd&=(O[...,2]>0.84)
        out[nm]=(P[hd],P[ap])
    return out
gm=gate_margins(Wc)
tab=[]
for u in range(256):
    row={'u':u}
    for nm in ('train','target'):
        ph,pa=gm[nm]
        row[nm+'_hold_p5']=np.percentile(ph[:,u],5); row[nm+'_app_p95']=np.percentile(pa[:,u],95)
        row[nm+'_hold_p95']=np.percentile(ph[:,u],95); row[nm+'_app_p5']=np.percentile(pa[:,u],5)
    # positive-hold orientation margin
    row['margin_pos']=min(row['train_hold_p5'],row['target_hold_p5'],-row['train_app_p95'],-row['target_app_p95'])
    row['margin_neg']=min(-row['train_hold_p95'],-row['target_hold_p95'],row['train_app_p5'],row['target_app_p5'])
    tab.append(row)
T=pd.DataFrame(tab)
print('unit 125:', T.loc[125,['train_hold_p5','target_hold_p5','train_app_p95','target_app_p95','margin_pos']].round(2).to_dict())
print(T.sort_values('margin_pos',ascending=False).head(8)[['u','train_hold_p5','target_hold_p5','train_app_p95','target_app_p95','margin_pos']].round(2).to_string())
print(T.sort_values('margin_neg',ascending=False).head(5)[['u','train_hold_p95','target_hold_p95','train_app_p5','target_app_p5','margin_neg']].round(2).to_string())
```