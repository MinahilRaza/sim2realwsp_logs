HYPOTHESIS: The target pot is scaled 1.2x, so its handles sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach (robot0 joint1 pre-clip about +3) has no height feedback relative to the handle, so it lands on the bar top or rim about 10 steps early. A secondary effect: it holds the pot about 2.8 cm lower than in training, close to the 10 cm threshold.

The correct pre-clip oracle shows how hard the approach is to fix with an additive drive. A deficit-gated upward drive barely changes target crossings at amplitude 1-2 (Pst 0.30/0.25). Amplitude 3 helps (0.17/0.10), but robot1 hovers in 65% of modelled target episodes and the drive misfires in training (hover 0.23/0.40). So an approach fix needs a large, multi-gated override, and the model's accuracy (about 1.6 cm error) is comparable to the effect I would be designing. Before committing runs there, I need to know how many target failures come from the approach and how many from a low or lost hold. A hold-height fix is cheap and was already found neutral in training (B, +2.1 cm). For each target episode I will list:
- the phase first-steps,
- the final pot-bottom height,
- the maximum pot-bottom height after step 100,
- whether success ever held and then was lost.

```python
half_tg, half_tr = 0.084, 0.07
rows_=[]
for i in range(20):
    pz_ = tg['obs'][i,:,2]; bot_ = (pz_ - half_tg - 0.80)*100
    ph_ = tg['phases'][i]
    rows_.append(dict(seed=int(tg['seed'][i]), succ=bool(tg['success'][i]), ret=round(float(tg['episode_return'][i]),1),
        r0=tg['phase_first_step'][i,0], r1=tg['phase_first_step'][i,1], g0=tg['phase_first_step'][i,2], g1=tg['phase_first_step'][i,3],
        lift=tg['phase_first_step'][i,4], sc=tg['phase_first_step'][i,5], succ_frac=round(ph_[100:,5].mean(),2),
        bot_end=round(bot_[-1],1), bot_max=round(bot_[100:].max(),1), bot_med=round(np.median(bot_[300:]),1),
        both_g_frac=round((ph_[100:,2]&ph_[100:,3]).mean(),2)))
print(pd.DataFrame(rows_).to_string())
```