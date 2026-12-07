HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. Gripper chatter that narrows the finger gap next to the shorter carton adds bump-triggered early closes. The gate holds the fingers fully open until 2 cm below the top, which addresses both.

The "settled" probe is not informative about stalls. With joint velocities zeroed, the policy intends to rise (+11 to +43 mm) in every state, including the normal below-threshold ones, and this is identical for the original weights because the gate only touches the gripper. A stopped hand is the policy's learned "contact, so close and lift" cue. So if the hand is stopped above the threshold with the fingers held open, the expected result is a rise and retry, not a deadlock. The recorded target retries (seeds 6, 9, 11, 12) show such retries can succeed well within the 500 steps.

To complete the comparison of the two fundamentally different fixes, I will run the same continued-descent probe for the contact latch WB and the height gate WG, in both environments:
- the depth at which each first commands close,
- how often it closes at all within 6.5 cm.

I expect the gate to close just below −2 cm in every case. The latch should either not close during free descent (waiting for contact) or close wherever the reflex fires. That would make its clamp height depend on what the hand happens to touch.

```python
rows_=[]
for _,r_ in dfc.iterrows():
    D = tr if r_.env=='tr' else tg
    ob_state = D['obs'][int(r_.e), int(r_.t_on)]
    out_r = dict(env=r_.env, e=int(r_.e), s_on=r_.s_on)
    for nm_, Wn in [('G2',WG),('WB',WB)]:
        s_, g_, dz_ = descent_probe(ob_state, Wn)
        ic = np.where(g_>0)[0]
        out_r[nm_+'_s_close'] = s_[ic[0]] if len(ic) else np.nan
    rows_.append(out_r)
dpp = pd.DataFrame(rows_)
for env_ in ['tr','tg']:
    d_ = dpp[dpp.env==env_]
    for nm_ in ['G2','WB']:
        v_ = d_[nm_+'_s_close']
        print(f'{env_} {nm_}: closes within probe {v_.notna().mean():.2f}; close s pct10/50/90 {np.nanpercentile(v_,[10,50,90]).round(3)}; frac closing in gable zone (s>-0.02) {np.mean(v_>-0.02):.2f}')
    print(f'{env_} original onset s pct10/50/90 {np.percentile(d_.s_on,[10,50,90]).round(3)}; frac in gable zone {np.mean(d_.s_on>-0.02):.2f}')
```