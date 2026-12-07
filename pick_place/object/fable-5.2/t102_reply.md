HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

The crude geometric check did not work and I will not use it. The hand is still sweeping sideways and forwards when the site reaches top height (median sideways offset 11 mm at the top level in the target, 6 mm a centimetre lower), the hand is tilted, and the grasp half-gaps (18–19 mm aligned, 24–27 mm diagonal) suggest the carton tapers near its top. So "carton half-extent plus offset" comes out wider than fully open fingers in over 10% of approaches, including recorded successes. It also showed that in seeds 0 and 6 the fingers were at 21.6 mm when the site was at top height yet touched nothing, because the hand was not yet over the carton. So the interlock is more conservative than strictly necessary (it ignores horizontal position), which costs nothing as long as the dive is preserved.

The 35 mm width therefore rests on two empirical bounds: failures touched from above at half-gaps up to 29.7 mm, so the dither floor of 32.3 mm clears them; and widths of 36 mm or more raise the modelled abort rate. Before saving I run three last model checks on the chosen interlock: the 20 recorded target approaches per episode, the tall training carton, and cartons 8 mm shorter and taller than the target one, to confirm the size-aware depth reading keeps the rule working if the height varies.

```python
WD2=cand_D(d0=0.014,f_safe=0.035,a=3.0)
print('=== 20 recorded TARGET approaches (model) ===')
dfT,roT,depT=eval_gate3(WD2,tg,None,'D2',back=30)
print('     ',band_stat(roT,depT))
dfT['seed']=[int(tg['seed'][int(e)]) for e in dfT.ep]; dfT['succ']=[bool(tg['success'][int(e)]) for e in dfT.ep]
print(dfT[['seed','succ','cls','d33','d30','d25','max_depth','fmin_shallow','dive_rate']].sort_values('succ').round(2).to_string())
dfO,roO20,depO20=eval_gate3(Worig,tg,None,'orig',back=30); print('     ',band_stat(roO20,depO20))
print('=== size robustness: 100 train initial states, carton rest height varied (model) ===')
for mz,lab in ((MZ_T-0.008,'carton origin 8 mm lower (top %.1f cm)'%((Z_FLOOR+TOP_RATIO*(MZ_T-0.008-Z_FLOOR)-0.8)*100)),(MZ_T+0.008,'carton origin 8 mm higher (top %.1f cm)'%((Z_FLOOR+TOP_RATIO*(MZ_T+0.008-Z_FLOOR)-0.8)*100))):
    df_,ro_,dep_=eval_gate3(WD2,tr,mz,'D2 '+lab[:28],back=18); print('     ',band_stat(ro_,dep_))
print('=== training environment (tall carton) ===')
df_,ro_,dep_=eval_gate3(WD2,tr,None,'D2 tall carton',back=18); print('     ',band_stat(ro_,dep_))
```