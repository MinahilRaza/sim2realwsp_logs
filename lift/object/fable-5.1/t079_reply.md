HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.5 cm constant bias along the finger axis because its lateral command blends a relative (gripper-to-cube) term with an absolute pull toward y ≈ −1.5 cm; the pull also anchors the arm while holding, so the robust fix is to rebalance the two pathways (halve the absolute pull about the late-descent reference, relative gain ×1.3) and centre the set point with a finger-gated perceived-cube shift.

The self-consistent evaluation (arm placed at each candidate's own lateral settle) shows the approach gripper command is as negative as the base's (−0.70) with zero early positive commands for all candidates, so the early-closing worry was an artefact of evaluating on the recorded uncentred trajectories. I adopt the late-descent-reference variant (F = f 0.5, k 1.3, gated 4.4 mm): it has the same tracking (slope 0.19, mean ≈ 0) as M1 but keeps the hover equilibrium at the recorded position (+0.4 cm) with stiffness −0.008…−0.009/cm. I now run the full check battery on F (settle with difference-in-prediction, hover vz/a7, hover profile, phase report train/target, saturation per phase, recovery decisions, extrapolation) and, if consistent with the earlier results, save it as the submitted edit with a backup.

```python
F = gated_cube_shift_y(Wld, 0.0044)
score_settle(F, 'F = f0.5 k1.3 ref=ld + gate 4.4mm')
sf_tr=settle_by_ep(F,Ol,epl); sf_tg=settle_by_ep(F,Ol_tg,ep_tg)
est_tr_f = rec_ep.loc[sf_tr.index] + (sf_tr - sb_tr); est_tg_f = rec_tg + (sf_tg - sb_tg)
print('diff-in-prediction estimate F settle (cm): train mean %+.2f sd %.2f p95|.| %.2f max|.| %.2f | target mean %+.2f sd %.2f max|.| %.2f ; target max offset+extent %.2f' % (
    est_tr_f.mean()*100, est_tr_f.std()*100, np.percentile(est_tr_f.abs(),95)*100, est_tr_f.abs().max()*100, est_tg_f.mean()*100, est_tg_f.std()*100, est_tg_f.abs().max()*100, max((abs(est_tg_f[e])+tgt.ext[e])*100 for e in sf_tg.index)))
print('train |offset|>0.7cm: recorded %.2f F est %.2f ; >1.0cm: %.2f -> %.2f' % ((rec_ep.abs()>0.007).mean(), (est_tr_f.abs()>0.007).mean(), (rec_ep.abs()>0.01).mean(), (est_tr_f.abs()>0.01).mean()))
print('hover profile train %s | target %s' % (np.round(hover_profile(F,O_hover_tr),4), np.round(hover_profile(F,O_hover_tg),4)))
for env,Oh in [('tr',O_hover_tr),('tg',O_hover_tg)]:
    a2=act_w(F,Oh); ab=act_w(Wbase,Oh); print('%s hover vz base %.5f F %.5f | a7 mean %.2f -> %.2f | release frac %.2f -> %.2f' % (env, vz(ab).mean(), vz(a2).mean(), ab[:,7].mean(), a2[:,7].mean(), (ab[:,7]<0).mean(), (a2[:,7]<0).mean()))
phase_report(F, otr, atr, range(100), dtr, 'F vs original, train'); phase_report(F, otg, atg, range(20), dtg, 'F vs original, target')
sf_=sat_by_phase(F,otr,range(100),dtr)
for p in sb_: print('%-9s sat base %s | F %s' % (p, sb_[p], sf_[p]))
for t in [112,204]:
    seg=otg[2,t-2:t+6]; print('ep2 re-open t=%d: base %s | F %s' % (t, np.round(act_w(Wbase,seg)[:,7],2), np.round(act_w(F,seg)[:,7],2)))
Af=act_w(F,Oap); print('approach corr(vy,g2c_y) F %.2f ; vx/vz %+.4f/%+.4f (base %+.4f/%+.4f)' % (np.corrcoef(vlat(Af)[:,1],Oap[:,8])[0,1], vlat(Af)[:,0].mean(), vlat(Af)[:,2].mean(), Vb[:,0].mean(), Vb[:,2].mean()))
_,p0,h0f,_,_,_ = policy_forward(F, Xs); print('F frac |h0|>0.99: %.3f (base 0.018)' % (np.abs(h0f)>0.99).mean())
```