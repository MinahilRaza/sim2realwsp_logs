HYPOTHESIS: The target handle resists turning (lags at contact, returns slowly when released — a heavily damped/frictional handle joint); the policy's push is attenuated in the resulting states (eef drifts forward/below the lever, fingers close) and it eventually reverts to re-reaching, so the handle stalls at ≈0.9 rad and never reaches the ≈1.3 rad latch release.

In target ep2 the push stays at 0.8–1.3 (vs 1.6–1.9 in training) while the handle turns at a normal rate, but the eef drifts 2.3 cm toward the robot and 1.5 cm below the lever and the fingers close; the handle stalls at 0.92 and the policy switches back to reaching (push −0.46 at t=170). Output gain scaling cannot fix this because the pre-clip push itself goes to zero in those states. To see what distinguishes the 4 target episodes that did turn the handle fully (1, 19, 0, 7) from the 16 failures, I compare turn-phase gripper opening, eef–lever offsets (dy, dz), push and joint speed between target successes and failures and against training. If the successes have open fingers and training-like offsets, then the state deviations (not the handle resistance per se) decide success, and an edit that keeps the fingers open and sustains the push is justified.

```python
def turn_stats(O,A,eps,label):
    rows=[]
    for e in eps:
        m=mtg_or(O,e)
        if m.sum()<5: continue
        o=O[e][m]; a=A[e][m]
        rows.append([e, m.sum(), o[:,60].mean(), o[:,10].mean(), o[:,11].mean(), o[:,12].mean(), push(a).mean(), np.abs(o[:,35:42]).mean(), a[:,7].mean(), O[e,:,13].max()])
    df=pd.DataFrame(rows,columns=['ep','n','grip','dx','dy','dz','push','|jvel|','a7','hmax']); print(label); print(df.round(3).to_string(index=False)); return df
def mtg_or(O,e): return phase_mask(O[e])
dtg=turn_stats(Otg,Atg,range(20),'TARGET')
dtr=turn_stats(Otr,Atr,range(20),'TRAIN (first 20)')
print('target successes (1,19) + partial (0,7) vs failures means:')
succ=dtg[dtg.ep.isin([0,1,7,19])]; fail=dtg[~dtg.ep.isin([0,1,7,19])]
print(pd.DataFrame({'succ':succ.mean(numeric_only=True),'fail':fail.mean(numeric_only=True),'train':dtr.mean(numeric_only=True)}).round(3).T.to_string())
```