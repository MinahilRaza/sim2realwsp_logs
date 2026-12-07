HYPOTHESIS: A 2-step action delay in the target environment turns the policy's fast feedback loop into a slow limit cycle. That ringing loosens the grasp (the cube sits lower in the hand) and destabilises reach and grasp.

Run 42 shows a clear change in the oscillation spectrum during the hold phase. In training, joint-velocity oscillation peaks at 8.6–10 Hz, i.e. step-to-step chatter near Nyquist, so the policy's loop is already high-gain. In target it peaks at 1.4–1.7 Hz, a period of about 14 steps, which is the signature of a loop destabilised by extra delay. Action saturation is also 2–3x higher. Held eef height is unchanged (about 0.862 in both). But the cube sits lower relative to the eef in target (cube_rel about −0.012 vs −0.004), so the hold-height deficit comes from the grasp slipping or being placed badly, not from the arm set point. To design a fix I need a quantitative plant model, so I am fitting ARX models of the data per joint in both environments. Each predicts next joint velocity from current velocity, lagged actions, and position change over the last 2 steps. The aim is to confirm the delay structure and whether the delayed target is relative to the joint position at application time. A pure lag (β2 nonzero, β0 ≈ 0 in target, same α) confirms a simple transport delay. A significant position-difference term would mean the delayed targets are anchored to stale positions, which changes how the compensation must be designed.

```python
def arx(D, idxs, lags=(0,1,2,3,4), use_dq=True):
    res=[]
    for j in range(7):
        X=[];Y=[]
        for e in idxs:
            o=D['obs'][e]; a=D['actions'][e]
            q=o[:,F['joint_pos']][:,j]; v=o[:,F['joint_vel']][:,j]
            for t in range(6,499):
                row=[v[t]]+[a[t-L,j] for L in lags]
                if use_dq: row.append((q[t]-q[t-2]))
                X.append(row); Y.append(v[t+1])
        X=np.array(X);Y=np.array(Y)
        c,*_=np.linalg.lstsq(X,Y,rcond=None)
        r2=1-((Y-X@c)**2).sum()/((Y-Y.mean())**2).sum()
        res.append(list(np.round(c,4))+[round(r2,3)])
    cols=['alpha']+[f'b{L}' for L in lags]+(['dq2'] if use_dq else [])+['R2']
    return pd.DataFrame(res,columns=cols)
print("TRAIN (eps 0-19)"); print(arx(tr,range(20)).to_string())
print("TARGET"); print(arx(tg,range(20)).to_string())
print("TARGET no dq term"); print(arx(tg,range(20),use_dq=False).to_string())
```