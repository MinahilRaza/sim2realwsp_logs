HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.5 cm constant bias along the finger axis because its lateral command blends a relative (gripper-to-cube) term with an absolute pull toward y ≈ −1.5 cm; the pull also anchors the arm while holding, so the robust fix is to rebalance the two pathways (halve the absolute pull, raise the relative gain moderately) and centre the constant bias with a finger-gated cube shift.

No hidden unit is saturated in hover yet active in descent, so the network has no usable phase gate and the lateral fix must be the linear rebalancing compromise. I choose f=0.5 (absolute-y pull halved, reference = hover mean so no added hover push), k=1.3 on the relative g2c_y pathway (tracking ratio up, hover stiffness untouched, joint-2 saturation 2 %), and a finger-gated perceived cube shift δ to zero the constant bias. I now measure the settle shift per cm of perceived cube shift for this candidate to set δ, then run the full check battery (settle train/target with the difference-in-prediction estimate, hover vz/a7, hover lateral profile, phase-wise |Δa|, saturation, recovery decisions). Expected: settle mean ≈ 0 and slope ≈ 0.18 in both environments, hover vz ≥ base, stiffness ≈ −0.007/cm.

```python
M0 = gain_g2c_y(compress_abs_lateral(Wbase, 0.5), 1.3)
# settle shift per cm of ungated perceived cube shift (cube_y + g2c_y)
def shift_cube_ungated(Wd_in, delta):
    W0n=Wd_in['W0'].copy(); b0n=Wd_in['b0'].copy(); b0n += (W0n[:,8]/sd[8]+W0n[:,1]/sd[1])*delta; return with_edit(W0n,b0n)
f0=lambda O: act_w(M0,O); f5=lambda O: act_w(shift_cube_ungated(M0,0.005),O)
s0=np.nanmedian(Ol[:,8]-settle_dy(f0,Ol)); s5=np.nanmedian(Ol[:,8]-settle_dy(f5,Ol))
print('M0 settle median %.4f ; with +0.5cm perceived cube shift %.4f -> shift ratio %.2f per unit' % (s0, s5, (s0-s5)/0.005))
ratio = (s0-s5)/0.005
# use mean (train+target) settle of M0 to set delta
pg0_tr = Ol[:,8]-settle_dy(f0,Ol); pg0_tg = Ol_tg[:,8]-settle_dy(f0,Ol_tg)
m0 = 0.5*(np.nanmean(pg0_tr)+np.nanmean(pg0_tg)); delta = m0/ratio
print('M0 settle mean train %.4f target %.4f -> delta = %.4f m' % (np.nanmean(pg0_tr), np.nanmean(pg0_tg), delta))
delta = round(delta, 4)
M1 = gated_cube_shift_y(M0, delta)
score_settle(M1, 'M1 = f0.5 k1.3 + gated %.1fmm' % (delta*1000))
sm_tr=settle_by_ep(M1,Ol,epl); sm_tg=settle_by_ep(M1,Ol_tg,ep_tg)
est_tr_m = rec_ep.loc[sm_tr.index] + (sm_tr - sb_tr); est_tg_m = rec_tg + (sm_tg - sb_tg)
print('diff-in-prediction estimate M1 settle (cm): train mean %+.2f sd %.2f p95|.| %.2f max|.| %.2f | target mean %+.2f sd %.2f max|.| %.2f' % (
    est_tr_m.mean()*100, est_tr_m.std()*100, np.percentile(est_tr_m.abs(),95)*100, est_tr_m.abs().max()*100, est_tg_m.mean()*100, est_tg_m.std()*100, est_tg_m.abs().max()*100))
print('target max offset+extent: %.2f cm (recorded 4.92; eps>=4.2: %d)' % (max((abs(est_tg_m[e])+tgt.ext[e])*100 for e in sm_tg.index), sum((abs(est_tg_m[e])+tgt.ext[e])*100>=4.2 for e in sm_tg.index)))
print('train |offset|>1.0cm: recorded %.2f, M1 est %.2f ; >0.7cm: recorded %.2f, M1 est %.2f' % ((rec_ep.abs()>0.01).mean(), (est_tr_m.abs()>0.01).mean(), (rec_ep.abs()>0.007).mean(), (est_tr_m.abs()>0.007).mean()))
print('hover profile train %s | target %s' % (np.round(hover_profile(M1,O_hover_tr),4), np.round(hover_profile(M1,O_hover_tg),4)))
for env,Oh in [('tr',O_hover_tr),('tg',O_hover_tg)]:
    a2=act_w(M1,Oh); ab=act_w(Wbase,Oh); print('%s hover vz base %.5f M1 %.5f | a7 mean base %.2f M1 %.2f | rel frac base %.2f M1 %.2f' % (env, vz(ab).mean(), vz(a2).mean(), ab[:,7].mean(), a2[:,7].mean(), (ab[:,7]<0).mean(), (a2[:,7]<0).mean()))
```