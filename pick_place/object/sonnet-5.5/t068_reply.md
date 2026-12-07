HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. Gripper chatter that narrows the finger gap next to the shorter carton adds bump-triggered early closes. The gate holds the fingers fully open until 2 cm below the top, which addresses both.

The continued-descent comparison separates the two fixes clearly.

| Metric | Gate G2 (train) | Gate G2 (target) | Contact latch WB (train) | Contact latch WB (target) | Original (train) | Original (target) |
|---|---|---|---|---|---|---|
| Closes during free descent | 100% | 95% (seed 5 needs a deeper probe; it closes at −2.3 cm) | 47% | 30% | – | – |
| Median close height s | −2.5 cm | −2.4 cm | – | – | – | – |
| Closes in gable zone | 0% | 0% | 4% | 15% | 44% | 70% |

WB waits for contact, so its clamp height depends on whatever the hand touches; G2 closes in a fixed band. G2 is the better fix.

Remaining robustness checks:
- **Collateral size:** compare the arm changes from the folded units with the policy's own step-to-step action variation.
- **Unit choice:** compare collateral when units 137 and 229 are repurposed instead of 88 and 222.
- **s0 sensitivity:** check the predicted close band for s0 = −1.5 and −2.5 cm.

If the collateral is small next to natural action variation, and the s0 neighbours shift the band by roughly their offset, the choice of −2 cm is not knife-edge.

```python
# reference: step-to-step arm action variation of the original policy
aa = base_a.reshape(120,500,8) if False else None
d_step = np.concatenate([np.abs(np.diff(np.clip(policy_forward(Worig, otr.reshape(-1,64))[-1],-1,1).reshape(100,500,8),axis=1)).reshape(-1,8),
                         np.abs(np.diff(np.clip(policy_forward(Worig, otg.reshape(-1,64))[-1],-1,1).reshape(20,500,8),axis=1)).reshape(-1,8)])
print('original step-to-step |a_t - a_t-1| arm: mean', d_step[:,:7].mean().round(4), ' median', np.median(d_step[:,:7]).round(4))
# alternative unit choice
WG_alt = build_gate2b(Worig, -0.02, 8.0, u1=137, u2=229)
evaluate(WG_alt, 'G2 units(137,229)')
# s0 sensitivity on target/train descent probe
for s0_ in (-0.015,-0.025):
    Wn = build_gate2b(Worig, s0_, 8.0)
    vals = {'tr':[], 'tg':[]}
    for _,r_ in dfc.iterrows():
        D = tr if r_.env=='tr' else tg
        s_, g_, dz_ = descent_probe(D['obs'][int(r_.e), int(r_.t_on)], Wn, shifts=np.arange(0,-0.0901,-0.005))
        ic = np.where(g_>0)[0]; vals[r_.env].append(s_[ic[0]] if len(ic) else np.nan)
    for env_ in vals: print(f's0={s0_} {env_}: close s pct10/50/90 {np.nanpercentile(vals[env_],[10,50,90]).round(3)}  closes {np.mean(~np.isnan(vals[env_])):.2f}')
```