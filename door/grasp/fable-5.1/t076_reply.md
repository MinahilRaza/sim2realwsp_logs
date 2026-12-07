HYPOTHESIS: in marginal contacts the policy keeps running its approach routine (open fingers) rather than clamping the engaged lever; the target's lower friction makes such marginal contacts and in-grasp lever slides more frequent; a clamping signal added through an engagement-selective hidden unit could fix the pull-phase slide, and the critical contact-moment decision needs a cue that fires at first lever engagement.

The population direction separates approach (−8…−5) from engaged phases (+7…+9) but the decisive states — first contact and the sliding segment — sit near 0, so a linear readout gate along it cannot be clean, and it would also disturb the fist phase. Instead I'll examine single engagement-selective units (e.g. unit 148, and a looser selection) whose tanh saturation gives a sharper gate: their time course around contact in the ep 14 twins (train clamps at t≈58, target opens) and in the sliding/stuck segments, to see whether any unit switches on at first lever engagement (hq > ~0.05) while staying off during the approach.

```python
sel2=(M.turn>0.5)&(M.pull>0.5)&(M.fist.abs()<0.35)&(M.open.abs()<0.35)
cands=list(M[sel2].index); print("looser candidates:",cands); print(M.loc[cands].round(2).to_string())
for u in cands:
    print(f"unit {u}: ep14 train t40..110 step 5:", np.round(H1[14,40:111:5,u],2))
    print(f"          ep14 target             :", np.round(H1tg[14,40:111:5,u],2))
    print(f"          ep11 train (slide)       :", np.round(H1[11,40:111:5,u],2), " stuck mean", H1[m_stuck,u].mean().round(2), " target ep5 t50-130", H1tg[5,50:130,u].mean().round(2))
print("hq ep14 train:",np.round(Otr[14,40:111:5,13],2)); print("hq ep14 target:",np.round(tg['obs'][14,40:111:5,13],2))
```