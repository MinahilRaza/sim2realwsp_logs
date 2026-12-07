HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy gates robot0's lift on robot0's finger velocity, so the slower closing reads as "almost done": robot0 rises, its own momentum keeps it rising, and it leaves the handle before clamping.

The fallback gate F suppresses robot0's lift during closing a bit more than A in the open-loop sums:
- seed 65: +30.8 → A +16.1, F +9.6;
- seed 72: +27.1 → A +12.6, F +9.8;
- seed 56: +16.8 → A +3.5, F +0.8.

F has smaller approach-phase side effects in training (robot0 mean max change 0.077 vs 0.209 for A). But repurposing two working units has a cost:
- held-phase actions shift in both environments (mean 0.036-0.040, about double A's);
- robot0's gripper command flips sign in 4.7% of target low-grasp states (A: 0.7%), so F perturbs gripper decisions.

The open-loop sums are dominated by momentum the original policy already built up. The fairer comparison is the momentum-frozen sum, with robot0's joint velocities and accelerations held at their values at the start of each closing window. I will compute that for orig, A and F over all target windows and all training windows. That shows how far each candidate brings the target closing behaviour back to the training reference, and how much each changes training closing behaviour.

```python
def frozen_window_sums(d, eps, Wlist):
    rows=[]
    for e,t0,t1 in closing_windows(d,eps):
        O=d['obs'][e,t0:t1].copy(); O[:,40:54]=O[0,40:54]
        r=dict(ep=e, dur=t1-t0, gap_end=round(d['obs'][e,t1,65]-d['obs'][e,t1,66],3))
        for nm,Wx in Wlist:
            l0=lift_intent(policy_act(Wx,O))[0]; r['F0_'+nm]=round(l0.sum(),1); r['pos_'+nm]=round(np.clip(l0,0,None).sum(),1)
        rows.append(r)
    return pd.DataFrame(rows)
WL=[('o',Worig),('A',WA),('F',WF)]
fz_tg=frozen_window_sums(tg,range(20),WL); fz_tg['seed']=seeds[fz_tg.ep]; print(fz_tg.to_string())
fz_tr=frozen_window_sums(tr,range(100),WL)
print('train windows: median / p90 of frozen sums'); print(fz_tr.describe(percentiles=[0.5,0.9]).loc[['50%','90%','mean']].round(2).to_string())
print('target (shift-attributable failures 56,65,72,73,79 + 53): mean pos_ o/A/F', fz_tg[fz_tg.seed.isin([53,56,65,72,73,79])][['pos_o','pos_A','pos_F']].mean().round(2).tolist())
print('target successes 0-9: mean pos_ o/A/F', fz_tg[fz_tg.seed<10][['pos_o','pos_A','pos_F']].mean().round(2).tolist())
```