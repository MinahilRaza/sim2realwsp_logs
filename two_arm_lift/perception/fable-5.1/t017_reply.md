HYPOTHESIS: the target's +1 cm world-x bias on the observed pot/handle position (plus 3 mm white noise) makes robot0 chase an apparent lateral error whose learned response is coupled into forward/upward motion and a weaker close command, so robot0 stops too high and misses or only marginally grasps the bar; robot1's response to the same bias is a pure lateral shift.

The remaining white noise is benign where it could matter most: in the hold phase the joint commands are saturated so the noise does not change the commanded motion, and gripper-command sign flips occur in only 0.04% (robot0) / 0.7% (robot1) of hold states, comparable to the training policy's own marginal robot1 grip. Now I compare Fix A against fundamentally different alternatives on the same offline metrics: Fix C attenuates the first-layer columns of the five biased x inputs (halving both bias and noise effects but also the policy's lateral reach feedback), and Fix B compensates only the two relative gripper-to-handle x inputs. For each I report the residual mean action error on recorded pre-contact target observations versus the clean-observation actions, the damage on clean training approach states, and robot0's commanded descent on the recorded target approach states. Fix A should win on all three (zero residual, no damage).

```python
def eval_fix(Wf, label):
    af = np.array([policy_act(Wf, tg['obs'][k][t][None])[0] for k,s in enumerate(seeds) for t in range(0,18)])
    res_mean = (af-ac).mean(0); res_rms = np.sqrt(((af-ac)**2).mean(0))
    Acl = policy_act(Wf, O0); dmg = np.sqrt(((Acl-A_clean)**2).mean(0))
    Aft = policy_act(Wf, Ot); dft = cmd_disp(Ot, Aft, 0)
    print(f"{label}: target pre-contact residual |mean| max {np.abs(res_mean).max():.3f} (rms mean {res_rms.mean():.3f}) | damage on clean train approach (rms action change, mean over dims) {dmg.mean():.3f} max {dmg.max():.3f} | robot0 target-approach cmd disp (mm) {(1000*dft.mean(0)).round(2)} grip0 {Aft[:,7].mean():+.3f}")
eval_fix(W, 'original')
eval_fix(WA, 'Fix A (b0 shift, 5 x inputs)')
# Fix B: only relative fields
bias_vecB = np.zeros(119); bias_vecB[[13,16]] = 0.0099
WB = dict(W); WB['b0'] = b0 - (W0*(bias_vecB/std)[None,:]).sum(1)
eval_fix(WB, 'Fix B (b0 shift, g2h x only)')
# Fix C: attenuate x columns by 0.5 (and recenter so the mean input is unchanged? simple scaling of columns)
for fac in (0.5, 0.25):
    W0C = W0.copy(); W0C[:, POTX] *= fac
    WC = dict(W); WC['W0'] = W0C
    eval_fix(WC, f'Fix C (x columns x{fac})')
```