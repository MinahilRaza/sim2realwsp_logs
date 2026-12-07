HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull and the bias should centre the descent and avoid fingertip-on-cube collisions.

The data show that while the cube is held, negative a7 steps do not move the fingers at all (Δopening −0.00001/step, same as positive steps), so the modest rise in hover negative-step fraction under V1 is not a grip risk; the long negative runs are the re-opening in the collision-recovery episodes, not holding. Next I run the broader side-effect checks for L04 against the base: predicted hover equilibrium height (eq_height, both environments), per-phase action changes and joint saturation (phase_report), the arm-displacement response in other configurations (hover, early) to confirm the linearised joint edit behaves as intended away from the descent configuration, and the x-direction settle behaviour (should be unchanged).

```python
# equilibrium hover height prediction (as in earlier session): need per env from dtab 'need' column
need_tr = float(np.nanmean(dtr.need)) if 'need' in dtr else None; need_tg = float(np.nanmean(dtg.need)) if 'need' in dtg else None
print('need tr %.5f tg %.5f ; dzs grid' % (need_tr, need_tg), dzs[:3], '...', dzs[-3:])
for Wd,lab in [(Wbase,'base'),(L04,'L04')]:
    e_tr,_ = eq_height(Wd, O_hover_tr, need_tr); e_tg,_ = eq_height(Wd, O_hover_tg, need_tg)
    print('%-5s equilibrium height shift vs recorded hover: train %+.4f m  target %+.4f m  -> target hover cube z mean ~%.4f (recorded %.4f)' % (lab, e_tr, e_tg, O_hover_tg[:,2].mean()+e_tg, O_hover_tg[:,2].mean()))
phase_report(L04, otr, atr, range(100), dtr, 'L04 vs original, train')
phase_report(L04, otg, atg, range(20), dtg, 'L04 vs original, target')
phase_report(Wbase, otr, atr, range(100), dtr, 'base vs original, train')
# arm-y displacement response in various phases
for lab,O in [('descent',Od),('hover tr',O_hover_tr),('hover tg',O_hover_tg),('early',otr[:,0:20].reshape(-1,60))]:
    for Wd,wl in [(Wbase,'base'),(L04,'L04')]:
        f=lambda O_: act_w(Wd,O_); b_=vlat(f(O)); r=(vlat(f(move_arm(O,(0,0.01))))-b_)[:,1].mean()
        O2=O.copy(); O2[:,8]-=0.01; rg=(vlat(f(O2))-b_)[:,1].mean()
        print('%-9s %-4s dvy per cm arm +y: %.4f  (g2c-only part %.4f)' % (lab, wl, r, rg), end=' || ')
    print()
# joint saturation in approach (|a|>0.98) for base vs L04
Oap = np.concatenate([otr[i,20:int(t)-5] for i,t in zip(tr.ep,tr.t)])
for Wd,wl in [(Wbase,'base'),(L04,'L04')]:
    A2=act_w(Wd,Oap); print(wl, 'approach saturation frac per joint:', np.round((np.abs(A2[:,:7])>0.98).mean(0),3))
```