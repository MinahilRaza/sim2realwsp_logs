HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the trigger comes late and low, are hit hardest.

The policy's own timing on the tall carton gives a clear reference. In training successes the final closing phase starts a median of 0.4-1.5 cm below the top, the first touch comes at 1.2-2.0 cm and the grasp forms at 1.8-2.4 cm. In the target, successes have their first touch 1.7-3.0 cm below the top and failures 0.1-1.35 cm, whatever the depth at which closing started. So first-touch depth is what must be secured. From fully open that touch comes at least about 0.6 cm, and typically 1-1.5 cm, below the release. A uniform release at 1.7 cm (the saved gate) is safe on that count but leaves near cartons little time before the lower stop. A release at 0.9 cm for level hands (R2) is thin on the first-touch side. I will settle between them: the higher pad's contact point, taken as the grip-site height plus 2.5 cm times the roll (half the carton width), must be about 1 cm below the estimated top. That gives a grip-site release of about 1.1-1.4 cm for near cartons and 1.6-2.1 cm for far ones. I will build it (R3), rerun the release, stage and per-episode checks plus the arithmetic and single-precision checks, and save it if everything holds.

```python
R3 = cand_R(d0=0.004, k_r=0.025, c=10.0)
print('close fraction on open-fingered dive states vs grip-site depth below the estimated top (cm):')
for nm_,W_ in (('C3',C3),('R2',R2),('R3',R3)):
    print('  %-3s TARGET near:'%nm_, release_by_group(W_, Xnear, 0.0578)); print('  %-3s TARGET far :'%nm_, release_by_group(W_, Xfar, 0.0578))
    print('  %-3s TRAIN  near:'%nm_, release_by_group(W_, Xnear_tr, 0.0749)); print('  %-3s TRAIN  far :'%nm_, release_by_group(W_, Xfar_tr, 0.0749))
stage_effect2(tr,'TRAIN R3',R3); stage_effect2(tg,'TARGET R3',R3)
rows=[]
for e,s in enumerate(seeds):
    o = tg['obs'][e].astype(np.float64); fm = first_move(tg,e); h = o[:,51]-o[:,9]
    r0 = raw_out(Worig, o)[:,7]; rr = raw_out(R3, o)[:,7]; pre = (np.arange(500)<fm)&(np.arange(500)>20)
    ir = np.where((rr>0)&pre)[0]
    rows.append((s, bool(tg['success'][e]), round(float(yaxz_lin(o[fm-1:fm])[0]),2), (0.0578-h[fm-1])*100, int(((r0>0)&pre).sum()), len(ir), (0.0578-h[ir[0]])*100 if len(ir) else np.nan, rr[pre].max()))
print(pd.DataFrame(rows, columns=['seed','succ','roll_lin','first_touch_below_top_cm','close_steps_orig','close_steps_R3','first_close_below_top_R3','max_precontact_raw_R3']).round(2).sort_values('succ').to_string())
chk = policy_forward(R3, S_all[::5]); sR3 = S_all[::5][:,51] - (Z_FLOOR + TOP_RATIO*(S_all[::5][:,9]-Z_FLOOR)) + 0.004 - 0.025*yaxz_lin(S_all[::5])
print('gate arithmetic: max |pre0[229] - 250*s| = %.5f ; max |h1[190] - formula| = %.6f'%(np.abs(chk[1][:,229]-250*sR3).max(), np.abs(chk[4][:,190]-np.tanh(1.5*(1+np.tanh(250*sR3)))).max()))
hover_shift(tg, 'TARGET hover, R3', R3)
```