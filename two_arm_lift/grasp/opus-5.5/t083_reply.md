HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. The resulting slipping or off-centre grasp is what makes episodes fail.

The helper sources confirm my evaluation proxy. sim_gripper replaces robot0's finger observations with the fitted ramp model (target r=0.111, α=0.263), driven by the network's own a7, along recorded training trajectories. So "late" means the modelled fingers are not yet closed when the recorded lift starts. Now I want to explain the positive-yaw weakness from run 79. Per training episode I will compute four things: relative yaw, the edit's a7 offset in the 6 steps before the original close onset, the closing time in the target model with the edit versus the training-gripper closing time with the original policy, and the trained margin between closing and lift start. If the pre-onset offset is clearly lower at positive yaw, the gate units are under-activated there. If the offset is similar but the trained margin is shorter, the residual lateness comes from the training schedule itself and a gate change would not help. I also print the remaining helper sources (early_late, close_onset, first_below) so the analysis matches the earlier metric.

```python
for fn in ['early_late','close_onset','first_below','gap_at']:
    print(inspect.getsource(globals()[fn])[:900]); print('---')
Wc3 = current_weights()
rt,at_ = 0.211,0.318; rg,ag = 0.111,0.263
gs_tr_o,_ = sim_gripper(W_orig, obs_tr, rt, at_)
gs_tg_o,_ = sim_gripper(W_orig, obs_tr, rg, ag)
gs_tg_e,_ = sim_gripper(Wc3, obs_tr, rg, ag)
tc_tr = first_below(gs_tr_o,0.03,5); tc_o = first_below(gs_tg_o,0.03,5); tc_e = first_below(gs_tg_e,0.03,5)
v = obs_tr[:,0,10:12]-obs_tr[:,0,7:9]; yrel = np.degrees(np.arctan2(-v[:,0], v[:,1]))
print('yrel range', yrel.min().round(1), yrel.max().round(1))
ls = np.asarray(ls_tr)
# onset of closing command (orig) per episode
on = np.array([close_onset(W_orig, obs_tr[e]) for e in range(100)])
off_pre = np.full(100,np.nan); slope = np.full(100,np.nan)
for e in range(100):
    if on[e] > 8:
        seg = obs_tr[e, on[e]-6:on[e]][None]
        off_pre[e] = offset(Wc3, seg).mean()
        p = pre_out(W_orig, obs_tr[e, on[e]-10:on[e]+1][None])[0,:,7]; slope[e] = np.polyfit(np.arange(len(p)), p, 1)[0]
bins = [-61,-30,-10,10,30,61]
print('bin | n | off_pre | a7 slope pre-onset | margin ls - tclosed(train grip) | lag edit-tg vs train | lag orig-tg vs train | late(edit tclosed>ls)')
for lo_,hi_ in zip(bins[:-1],bins[1:]):
    m = (yrel>=lo_)&(yrel<hi_)&(on>8)&(tc_tr>=0)&(tc_e>=0)
    print(f'[{lo_:+d},{hi_:+d}) {m.sum():3d} | {np.nanmedian(off_pre[m]):.2f} | {np.nanmedian(slope[m]):.3f} | {np.median(ls[m]-tc_tr[m]):5.1f} | {np.median(tc_e[m]-tc_tr[m]):5.1f} | {np.median(tc_o[m]-tc_tr[m]):5.1f} | {np.mean(tc_e[m]>ls[m]):.2f}')
```