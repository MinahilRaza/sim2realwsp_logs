HYPOTHESIS: The weaker target fingers are pinned by the lever under the policy's advance push (lat ≳ +30 and/or z ≲ -3). The policy cannot see this because it reads aperture from finger 2, which gives the target-only deep jams. The one-sided hold grip reads as "closed", which weakens the pull (ep1 sag).

The refined quasi-static model still predicts that ep9 opens under the original policy, which is wrong. It is too noisy to rank candidates, so I will not use it as evidence beyond "A1 moves deep-jam pushes out of the full-stall regime". It did expose a real problem with output-side edits. The pure-lateral projection C' raised ep5's lateral push to +46 because the jam actions are saturated before clipping (pre-clip a[3] = 2.28), so output-row projections interact unpredictably with the clip. The better result from the min-norm C is partly luck from that interaction. The stronger, clip-independent evidence for A1 is this: in the recorded deep-jam states, A1's pushes (ep7 [-27,-26,+19], ep5 [-22,+21,-1], ep16 [-24,+10,+2], ep9 [-29,-38,+22]) match the pushes recorded during the two real escapes (lateral ≤ about +20-30, z ≥ about 0). I am leaning toward A1 alone. Next I need to show that it leaves clean approaches untouched in both environments. I will compute, per episode, the maximum and mean change in lateral and z push over approach states (phase 0, d < 6 cm) for all 100 training episodes, and separately for target episodes with and without deep jams. If clean target approaches and nearly all training approaches change by only a few mm, A1 acts only where finger 1 lags. That would confirm it targets the cause.

```python
def approach_change(Ob, Wd, eps):
    rows=[]
    for e in eps:
        idx=[t for t in range(500) if (Ob is Otr and ph_tr[e,t]==0 or Ob is Otg and ph_tg[e,t]==0) and np.linalg.norm(Ob[e,t,h2e])<0.06]
        if not idx: rows.append((e,0,np.nan,np.nan,np.nan,np.nan)); continue
        S_=Ob[e,idx]; c0=cmd_local_batch(S_,act(S_,Wor)); c1=cmd_local_batch(S_,act(S_,Wd))
        dl=c1[:,1]-c0[:,1]; dz=c1[:,2]-c0[:,2]; lag=1000*(-S_[:,61]-S_[:,60])
        rows.append((e,len(idx),round(np.abs(dl).mean(),1),round(np.abs(dl).max(),1),round(np.abs(dz).mean(),1),round(lag.max(),1)))
    return pd.DataFrame(rows,columns=['ep','n','mean|dlat|','max|dlat|','mean|dz|','max f1 lag mm'])
ac_tr=approach_change(Otr,W_A1,range(100)); ac_tg=approach_change(Otg,W_A1,range(20))
print('TRAIN (100 eps) A1 approach change: mean|dlat| median %.1f, 90%% %.1f, max %.1f; max|dlat| median %.1f, 90%% %.1f' %
      (ac_tr['mean|dlat|'].median(), ac_tr['mean|dlat|'].quantile(.9), ac_tr['mean|dlat|'].max(), ac_tr['max|dlat|'].median(), ac_tr['max|dlat|'].quantile(.9)))
print('train eps with max|dlat|>15:', ac_tr[ac_tr['max|dlat|']>15][['ep','max|dlat|','max f1 lag mm']].values.tolist())
deep_eps=[5,6,7,9,16]
print('TARGET clean eps:'); print(ac_tg[~ac_tg.ep.isin(deep_eps)].to_string(index=False))
print('TARGET deep-jam eps:'); print(ac_tg[ac_tg.ep.isin(deep_eps)].to_string(index=False))
```