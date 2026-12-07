HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's dip-and-close grasp depth is set by absolute arm height, so its first closure lands on or above the short carton's top, and recovery through slow retries often fails.

On the commit metric the model is biased: in training it commits about 10 steps later and 2.2 cm deeper than recorded. Taken relative to its own baseline, though, it is consistent with the virtual-world argument. Model training commit depth is −4.6 cm below the top; the target with original weights gives −0.6 cm, about 4 cm too high, which matches the recorded target (−0.2 cm against −2.6 cm recorded training). With Δ = 3.7 cm the target gives −5.1 cm, back at the model's training baseline, and larger Δ saturates there. Before relying on these numbers I want to know where the 10-step bias comes from, by comparing a recorded training trajectory with its model rollout from step 30 (hand z, xy distance to the carton, grip action, finger opening). Long-horizon drift in xy alignment would explain a late commit if the commit depends on xy alignment. The remedy would then be validating with shorter horizons and xy-matched states.

```python
for e in [0, 8]:
    o=tr['obs'][e]; a=tr['actions'][e]
    Zr,GOr,Ar=rollout(W_orig,o,a,30,60,shift=1)
    # also get modelled xy: rerun capturing obs
    print('train ep',e)
    for k in range(0,60,4):
        t=30+k
        print(t,'rec z %.4f grip %+.2f q %.4f | mod z %.4f grip %+.2f q %.4f'%(o[t,51],a[t,7],o[t,60]-o[t,61],Zr[k],Ar[k,7],GOr[k]))
```