HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs ~0.5 cm lower in the fingers, and the heavier payload adds ~0.7 cm steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube due to uncorrected lateral error along the finger axis.

The "perceive lower" edit is implemented exactly (edited network on real observations = original network on kinematically shifted observations, max deviation 2e-5) and behaves as intended: a 1 cm shift leaves the descent speed unchanged (relative inputs drive it), changes approach actions only mildly (mean 0.034), slows the descent at grasp onset by ~12% (≈0.1-0.2 cm higher grasp, tolerable for a 0.35 cm taller cube) and raises the hold command by +0.0008, i.e. ≈+1.3 cm of set point — matching the payload sag (0.7 cm) plus the lower hang of the bigger cube (0.5 cm). Before assembling the final combination I turn to the collision mode: I will map the policy's lateral response along the finger axis as a function of the gripper_to_cube y offset on descent states (to see whether it has a dead zone that scaling the input would shrink) and test scaling W0's g2c-y column by 1.5 and 2 on all phases, including the hold (where g2c y ≈ 0, so it should be inert); a dead-zone-like curve and inert hold behaviour would make the lateral-gain edit a safe complement.

```python
# lateral response curve along world y on descent states (t=40..75)
seg_o = otr[:, 40:76, :].reshape(-1,60); seg_a = atr[:,40:76,:].reshape(-1,8)
print('y-response (mean lateral y command, m/step) vs imposed g2c y:')
for gy in [-0.03,-0.02,-0.015,-0.01,-0.005,0,0.005,0.01,0.015,0.02,0.03]:
    O2 = seg_o.copy(); O2[:,8] = gy; v = vxy(act(O2)); print('  g2c y=%+.3f -> vy=%+.5f  vx=%+.5f vz=%+.5f a7=%+.2f' % (gy, v[:,1].mean(), v[:,0].mean(), vz(act(O2)).mean(), act(O2)[:,7].mean()))
print('x-response vs imposed g2c x:')
for gx in [0.0,0.01,0.02,0.04,0.06]:
    O2 = seg_o.copy(); O2[:,7] = gx; v = vxy(act(O2)); print('  g2c x=%+.3f -> vx=%+.5f vy=%+.5f vz=%+.5f' % (gx, v[:,0].mean(), v[:,1].mean(), vz(act(O2)).mean()))
def scale_y(Wd_in, s):
    out = dict(Wd_in); W0n = out['W0'].copy(); W0n[:,8] = W0n[:,8]*s  # normalised input scaling (mean ~0?)
    out['W0'] = W0n; out['b0'] = out['b0'] + out['W0'][:,8]*0  # mu[8] handled below
    # x8 = (g-mu)/sd ; perceiving s*g: x' = (s g - mu)/sd = s x + (s-1) mu/sd
    out['b0'] = Wd_in['b0'] + Wd_in['W0'][:,8]*((s-1)*mu[8]/sd[8])
    return out
print('mu, sd of g2c y:', mu[8].round(4), sd[8].round(4))
early = otr[:,0:20,:].reshape(-1,60); sets2 = dict(sets); sets2['early (t<20)'] = early
base2 = {n: act(O) for n,O in sets2.items()}
for s in [1.5, 2.0]:
    Wd = scale_y(W, s)
    print('--- scale g2c y x%.1f ---' % s)
    for n,O in sets2.items():
        A2 = act_w(Wd,O); A1 = base2[n]
        print('  %-16s mean|da|=%.4f max|da|=%.3f  vz %.5f->%.5f vy %+.5f->%+.5f a7 %+.3f->%+.3f' % (n, np.abs(A2-A1).mean(), np.abs(A2-A1).max(), vz(A1).mean(), vz(A2).mean(), vxy(A1)[:,1].mean(), vxy(A2)[:,1].mean(), A1[:,7].mean(), A2[:,7].mean()))
```