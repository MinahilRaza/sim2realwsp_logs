HYPOTHESIS: The target environment makes the arm about 0.71x as fast (joint stiffness roughly halved with critical damping, i.e. the training arm slowed in time by 0.71) and delays every action by two control steps; the policy's decisions depend on the joint speed it reads, so the slower arm produces premature gripper closing and sustained finger oscillation during the approach, which knocks the carton over or gives a bad grasp in most failed episodes; the dead time adds small oscillations but is not the main cause.

The phase table shows the edit acts where intended: in the target it changes the gripper command mainly in the approach (close share 0.35 to 0.19) and the closing window (0.81 to 0.62), leaves holding untouched (0.97 to 0.97, sign changed in 0.9% of steps) and delays the release slightly (close share over the compartment 0.44 to 0.63, the one-step shift seen before); arm command signs change in 4-6% of steps in every phase. The target episodes that keep a high approach close share under the edit are those whose recorded "approach" is really the long hunt around an already fallen carton, which says nothing about a fresh approach. To check that the mechanism does not depend on the 20 recorded initial states, I will use all 100 training rollouts as test situations: presenting each training approach state with joint velocity multiplied by 0.71 emulates what the target's slower arm shows for the same motion. The original network should then turn toward closing in most episodes (reproducing the target fault from training data alone), and the edited network, shown the same emulated states, must return exactly to the training commands; I will report the per-episode shares and how uniform the effect is across carton positions.

```python
def slow_arm(obs, a=0.71):
    o = obs.copy(); o[..., JV] = o[..., JV] * a; return o
emu = slow_arm(obs_tr)                      # training situations as a 0.71x arm would present them
o_orig_emu = outs_of(W_orig, emu); o_edit_emu = outs_of(Wc, emu)
print('edited network on emulated slow-arm states vs original network on true training states: max |diff| =', np.abs(o_edit_emu - bt_all).max())
m_ap = phase_masks(tr)['approach (to 10 before 1st grasp)']
has = m_ap.sum(1) > 10
sh_true = np.array([(bt_all[e][m_ap[e]][:, 7] > 0).mean() for e in range(100) if has[e]])
sh_emu = np.array([(o_orig_emu[e][m_ap[e]][:, 7] > 0).mean() for e in range(100) if has[e]])
sh_fix = np.array([(o_edit_emu[e][m_ap[e]][:, 7] > 0).mean() for e in range(100) if has[e]])
print(f'approach close-command share per episode (n={has.sum()} training rollouts):')
print(f'   original network, true training states      : mean {sh_true.mean():.3f}  median {np.median(sh_true):.3f}  90th pct {np.percentile(sh_true, 90):.3f}')
print(f'   original network, emulated slow-arm states  : mean {sh_emu.mean():.3f}  median {np.median(sh_emu):.3f}  90th pct {np.percentile(sh_emu, 90):.3f}   episodes with higher share than true: {(sh_emu > sh_true + 1e-9).mean():.2f}')
print(f'   edited network, emulated slow-arm states    : mean {sh_fix.mean():.3f}  (identical to the first row by construction)')
# mid-approach only (after the early brake phase): steps 15 .. grasp-10
m_mid = m_ap.copy(); m_mid[:, :15] = False
a7_true = bt_all[m_mid][:, 7]; a7_emu = o_orig_emu[m_mid][:, 7]
print(f'mid-approach (step 15 on): median a7 true {np.median(a7_true):+.2f} -> emulated slow arm {np.median(a7_emu):+.2f}; close share {np.mean(a7_true > 0):.3f} -> {np.mean(a7_emu > 0):.3f}; mean shift {np.mean(a7_emu - a7_true):+.2f}')
# dependence on carton start position (x, y) and rotation: shift of a7 by quadrant of the start bin
mx = obs_tr[:, 1, MP][:, 0]; my = obs_tr[:, 1, MP][:, 1]
print('mean a7 shift (emulated - true) in mid-approach by carton start region:')
for nm, sel in (('x<0.10,y<-0.25', (mx < 0.10) & (my < -0.25)), ('x<0.10,y>=-0.25', (mx < 0.10) & (my >= -0.25)), ('x>=0.10,y<-0.25', (mx >= 0.10) & (my < -0.25)), ('x>=0.10,y>=-0.25', (mx >= 0.10) & (my >= -0.25))):
    mm = m_mid & sel[:, None]
    print(f'   {nm:18s} episodes {sel.sum():3d}  shift {np.mean(o_orig_emu[mm][:, 7] - bt_all[mm][:, 7]):+.2f}  close share {np.mean(bt_all[mm][:, 7] > 0):.2f} -> {np.mean(o_orig_emu[mm][:, 7] > 0):.2f}')
print('target (recorded) mid-approach for comparison: close share', np.round((base_out[window_mask(tg, 15)][:, 7] > 0).mean(), 3))
```