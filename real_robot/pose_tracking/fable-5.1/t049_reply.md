HYPOTHESIS: cause (1) velocity-feedback instability — the policy's high-pass readout of joint/fingertip velocity across its 6 history frames, closed through the SDK trajectory follower's extra lag — fixed by a 6-frame moving-average velocity readout (B); cause (2) static error feedback too weak with the body frozen, partly mitigated by err5 ×1.5; goal 0 stays ~0.05–0.06 m short under any safe gain

Stronger forward-error gains do not rescue goal 0 (0.050–0.059 m) and make two training-goal situations diverge (90th-percentile final distance 0.87 m), so e1.5 is the right level and goal 0 remains a limitation of this policy with the body frozen (it fails in the training environment too). As a final offline check of the submitted edit (B+e1.5), I compare its actions with the original policy's on the recorded observations by phase: in calm training phases the arm actions should change little (the moving average of a smooth velocity ≈ the velocity), while on the oscillating target observations the action variability should drop markedly; I also record the overall statistics in the notes. Confirmation: small mean |Δa| on training observations (≲ 0.05) and a several-fold reduction of the oscillation-related action std on target observations.

```python
W_final = current_weights(); W_orig = {k: load_original(k) for k in NAMES}
print("edited tensors:", edited())
def phase_mask(data, e):
    L=data['length'][e]; d = np.linalg.norm(data['obs'][e,:L,OBS_FIELDS['hist5_err5']],axis=1)/5; return d
rows=[]
for label, data, idxs in [('train', tr, range(100)), ('target', tg, range(20))]:
    far=[]; mid=[]; near=[]; stds_o=[]; stds_n=[]
    for e in idxs:
        L=data['length'][e]; o=data['obs'][e,:L].astype(np.float32); d=phase_mask(data,e)
        ao = np.clip(policy_forward(W_orig,o)[-1][:,:6],-3,3); an = np.clip(policy_forward(W_final,o)[-1][:,:6],-3,3); da=np.abs(an-ao)
        far.append(da[d>0.3].mean() if (d>0.3).any() else np.nan); mid.append(da[(d<=0.3)&(d>0.1)].mean() if ((d<=0.3)&(d>0.1)).any() else np.nan); near.append(da[d<=0.1].mean() if (d<=0.1).any() else np.nan)
        if L>200: stds_o.append(ao[150:].std(0)); stds_n.append(an[150:].std(0))
    print(f"{label}: mean |a_new - a_orig| far(d>0.3) {np.nanmean(far):.3f}, mid {np.nanmean(mid):.3f}, near(d<0.1) {np.nanmean(near):.3f}; action std after step 150: orig {np.mean(stds_o,0).round(3)} new {np.mean(stds_n,0).round(3)}")
# effect on the recorded oscillation of target r1: fraction of oscillating action explained now (open-loop response to the recorded oscillating inputs)
e=1; L=tg['length'][e]; o=tg['obs'][e,150:L].astype(np.float32)
ao = policy_forward(W_orig,o)[-1][:,:6]; an = policy_forward(W_final,o)[-1][:,:6]
print("target r1 steps 150+: per-joint action std orig", ao.std(0).round(3), " new", an.std(0).round(3), " mean action orig", ao.mean(0).round(2), " new", an.mean(0).round(2))
open('/work/notes.md','a').write("""
## Run 48: stronger error gains (x2.5/x3 on err_x, or all x2) do NOT rescue goal 0 (.05-.06) and break 1-2 train inits -> keep e1.5.
## FINAL = B+e1.5 in /work/edited (= /work/best_2). best_1 = B alone.
""")
```