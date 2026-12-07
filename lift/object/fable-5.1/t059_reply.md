HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull and the bias should centre the descent and avoid fingertip-on-cube collisions.

The L04 residual is uncorrelated with cube x/y, size or perpendicular offset, and its worst cases (eps 7, 11, 26) are exactly those where the base predictor itself was off by 0.6–0.7 cm (late-descent states still 3 cm above the cube, not yet quasi-static), so most of the residual is predictor error rather than policy structure. A better estimate of L04's true offsets is a difference-in-prediction: recorded offset + (L04 prediction − base prediction), which cancels the state-specific predictor bias. I will compute this estimate for train and target episodes, the resulting offset+extent for the target episodes, and then save L04 as the new edit (backing up the previous one), since all checks so far support it.

```python
est_tr = rec_ep.loc[sl_tr.index] + (sl_tr - sb_tr)
rec_tg = tgt.g2cy.loc[sl_tg.index]; est_tg = rec_tg + (sl_tg - sb_tg)
print('difference-in-prediction estimate of L04 settle g2c_y (cm): train mean %+.2f sd %.2f max|.| %.2f | target mean %+.2f sd %.2f max|.| %.2f' % (
    est_tr.mean()*100, est_tr.std()*100, est_tr.abs().max()*100, est_tg.mean()*100, est_tg.std()*100, est_tg.abs().max()*100))
print('recorded (base):                                   train mean %+.2f sd %.2f max|.| %.2f | target mean %+.2f sd %.2f max|.| %.2f' % (
    rec_ep.mean()*100, rec_ep.std()*100, rec_ep.abs().max()*100, rec_tg.mean()*100, rec_tg.std()*100, rec_tg.abs().max()*100))
sums = pd.DataFrame(dict(ep=sl_tg.index, rec_sum=[(abs(tgt.off_f[e])+tgt.ext[e])*100 for e in sl_tg.index], est_sum=[(abs(est_tg[e])+tgt.ext[e])*100 for e in sl_tg.index]))
print('target offset+extent (cm): recorded >=4.2 in', (sums.rec_sum>=4.2).sum(), 'episodes, L04 estimate >=4.2 in', (sums.est_sum>=4.2).sum(), '; max L04 estimate %.2f' % sums.est_sum.max())
# fraction of training episodes with |offset| > 1 cm (would collide for a 45deg 2.5 cm cube: 3.54+1.0 > 4.5)
print('train |offset| > 1.0 cm: recorded %.2f, L04 estimate %.2f ; > 0.7 cm: recorded %.2f, L04 est %.2f' % ((rec_ep.abs()>0.01).mean(), (est_tr.abs()>0.01).mean(), (rec_ep.abs()>0.007).mean(), (est_tr.abs()>0.007).mean()))
# save L04
import shutil
save_edit('W0', L04['W0']); save_edit('b0', L04['b0'])
if os.path.exists('/work/best_2'): shutil.rmtree('/work/best_2')
shutil.copytree('/work/edited','/work/best_2')
chk_W = current_weights(); print('saved; edited =', edited(), ' max|W0-L04| %.2e' % np.abs(chk_W['W0']-L04['W0']).max())
```