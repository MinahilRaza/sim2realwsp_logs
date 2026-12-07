HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull and the bias should centre the descent and avoid fingertip-on-cube collisions.

The approach-phase changes of L04 are exactly the intended lateral correction: the lateral-y velocity command now tracks g2c_y (corr 0.69 vs 0.02 for the base, pointing toward the cube from the first steps) while vx/vz commands are unchanged, the large |Δa| sit on the joints that produce y motion (joints 0, 2), joint saturation barely changes, and the collision-recovery re-opening decisions are preserved (a7 still goes to −0.75 at the recorded re-open moments). Before saving I run the final robustness checks: per-episode settle offsets (medians) and the predicted finger-axis offset + half-extent for the 20 target episodes (should fall below the empirically safe 3.9 cm), the size of the weight change per input column, and hidden-unit saturation before/after, to make sure the edit does not push units out of their operating range.

```python
def settle_by_ep(Wd, O, ep_arr):
    f=lambda O_: act_w(Wd,O_); dy=settle_dy(f,O); pg=O[:,8]-dy
    return pd.Series(pg).groupby(ep_arr).median()
ep_tg = np.repeat([i for i,t in zip(dtg.ep,dtg.t) if not pd.isna(t)],3)
sb_tr=settle_by_ep(Wbase,Ol,epl); sl_tr=settle_by_ep(L04,Ol,epl); sb_tg=settle_by_ep(Wbase,Ol_tg,ep_tg); sl_tg=settle_by_ep(L04,Ol_tg,ep_tg)
print('per-episode median settle g2c_y (cm): train base mean %+.2f sd %.2f max|.| %.2f | L04 mean %+.2f sd %.2f max|.| %.2f' % (sb_tr.mean()*100, sb_tr.std()*100, sb_tr.abs().max()*100, sl_tr.mean()*100, sl_tr.std()*100, sl_tr.abs().max()*100))
print('                                       target base mean %+.2f sd %.2f max|.| %.2f | L04 mean %+.2f sd %.2f max|.| %.2f' % (sb_tg.mean()*100, sb_tg.std()*100, sb_tg.abs().max()*100, sl_tg.mean()*100, sl_tg.std()*100, sl_tg.abs().max()*100))
tgt = T2[T2.env=='target'].set_index('ep')
print('target episodes: recorded |off_f|+ext vs predicted with L04 (cm); collision threshold empirically between 3.9 and 4.6')
rows=[]
for e in sl_tg.index:
    rows.append(dict(ep=e, succ=tgt.succ[e], rec_sum=(abs(tgt.off_f[e])+tgt.ext[e])*100, L04_sum=(abs(sl_tg[e])+tgt.ext[e])*100, recorded_off=tgt.off_f[e]*100, L04_off=-sl_tg[e]*100))
print(pd.DataFrame(rows).round(2).to_string(index=False))
# weight change magnitude and saturation
dW = L04['W0']-Wbase['W0']; cols_changed = np.where(np.abs(dW).max(0)>1e-9)[0]
print('columns changed:', cols_changed, ' max|dW| per changed column:', np.round(np.abs(dW).max(0)[cols_changed],3), ' |db0| max %.3f' % np.abs(L04['b0']-Wbase['b0']).max())
Xs = np.concatenate([Oap[::5], O_hover_tr[::5], Oe_[::3], O_hover_tg[::3]])
for Wd,lab in [(Wbase,'base'),(L04,'L04')]:
    _,p0,h0_,_,_,_ = policy_forward(Wd, Xs); print('%s: frac |h0|>0.99: %.3f  mean|pre0| %.2f' % (lab, (np.abs(h0_)>0.99).mean(), np.abs(p0).mean()))
```