HYPOTHESIS: the target environment perturbs only the observed pot position (constant +0.99 cm world-x bias plus 3 mm white noise, propagated to the handle and gripper-to-handle fields); the bias makes robot0 chase an apparent lateral error whose learned response is coupled into forward/upward motion and a weaker close command, so robot0 stops too high and misses or only marginally grasps the bar.

The bias is a fixed world-frame offset: 0.0099 ± 0.0001 m in x with no significant y/z component, the per-episode spread (0.00066) equals what noise averaging alone predicts (0.00059), and it does not depend on the pot's yaw or table position, so a constant input-offset compensation is the right parametrisation and not tuned to particular episodes. To document the pathway inside the network, I now check how concentrated the bias effect is in the first hidden layer: I rank the h0 units by the size of their pre-activation shift (W0·δ) and measure how much of the bias-induced change in robot0's commanded eef displacement and gripper command is reproduced when only the top-k units receive the shift. A concentrated pathway would also indicate which units carry the lateral-error signal that couples into robot0's vertical motion.

```python
def forward_with_partial_shift(Wd, O, unit_mask):
    # apply bias to inputs but cancel the pre-activation shift on units not in unit_mask
    Wd2 = dict(Wd); Wd2['b0'] = Wd['b0'] - shift*(~unit_mask)
    return policy_act(Wd2, add_bias_batch(O, 0.0099))
order = np.argsort(-np.abs(shift))
Afull = policy_act(W, add_bias_batch(O0, 0.0099)); dfull = cmd_disp(O0[::4], Afull[::4], 0); dcl = cmd_disp(O0[::4], A_clean[::4], 0)
print('top units by |pre-activation shift|:', order[:12], np.abs(shift[order[:12]]).round(3))
for kk in (5, 10, 20, 40, 80):
    m = np.zeros(256,bool); m[order[:kk]] = True
    Ak = forward_with_partial_shift(W, O0, m); dk = cmd_disp(O0[::4], Ak[::4], 0)
    frac_act = ((Ak-A_clean)*(Afull-A_clean)).sum()/((Afull-A_clean)**2).sum()
    print(f'top {kk:3d} units: fraction of full action change explained {frac_act:.2f}; cmd disp change (mm) {(1000*(dk-dcl).mean(0)).round(2)} vs full {(1000*(dfull-dcl).mean(0)).round(2)}; grip0 change {(Ak-A_clean)[:,7].mean():+.3f} vs full {(Afull-A_clean)[:,7].mean():+.3f}')
# which inputs dominate the shift? contribution per field (norm of W0[:,i]*delta_i)
for i in POTX: print(OBS_FIELDS and [n for n in names if OBS_FIELDS[n].start==i][0], 'x: ||W0[:,i]*delta_i|| =', np.linalg.norm(W0[:,i]*0.0099/std[i]).round(3))
```