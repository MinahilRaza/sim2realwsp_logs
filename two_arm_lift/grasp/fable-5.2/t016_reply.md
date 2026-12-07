HYPOTHESIS: The policy uses robot0's finger velocity as its "still closing, do not lift" signal; in the target environment robot0's gripper slews at half rate, so the signal is half as strong, robot0's arm lifts before the fingers have clamped handle0, giving a missed or misplaced grip that later slips.

My alignment window was too strict (only one episode qualified), so the last run is only an anecdote: in that one frozen-arm sequence the lift command stayed at -13 while the fingers moved at the target speed, -18 with ×2, and rose to -3.4 once they stopped. I will redo the synthetic test so every episode contributes: start the simulated fingers fully open in each frozen "hand has arrived" state and close them at the target rate (0.1/step) and, as a reference, at the training rate (0.2/step). For each I report the lift command over time with velocity reading ×1, ×2 and ×3. The prediction: with the target-rate fingers the unedited network's lift command sits clearly higher (closer to lifting) than it does with training-rate fingers, and ×2 brings it back to the training-rate level.

```python
res={}
for speed in (0.2,0.1):
    for s in (1,2,3):
        L=[]; V=[]; G=[]
        for e in range(20):
            f0=full0_tg[e]
            if f0<=0 or f0>150: continue
            lo=max(f0-20,0); tb=lo+int(np.argmin(obs_tg[e,lo:f0+1,56]))
            O,c,p,v = synth_seq(obs_tg[e,tb], speed, nsteps=28, c_start=-1.0, p_start=0.039)
            out=raw_out(W,with_scale(O,s))
            L.append(lift_from_out(out)[0]); V.append(v*1000); G.append(out[:,7])
        res[(speed,s)]=(np.array(L),np.array(V),np.array(G))
for k,(L,V,G) in res.items():
    print('speed',k[0],'scale',k[1],'n',len(L))
    print('  qvel ', V.mean(0).round(0))
    print('  lift0', L.mean(0).round(1))
    print('  frac lift0>5:', (L>5).mean(0).round(2))
    print('  a7   ', G.mean(0).round(2))
```