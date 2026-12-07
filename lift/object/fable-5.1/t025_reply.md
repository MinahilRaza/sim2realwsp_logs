HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs ~0.5 cm lower in the fingers, and the heavier payload adds ~0.7 cm steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube because the policy descends with a learned +0.8 cm set point offset along the finger axis (plus tracking residual), which the 8 cm opening no longer tolerates for a 4.9 cm rotated cube.

The lateral response curve reveals that the policy does track y (gain ≈0.015 m/step per m) but around a set point of +0.8 cm (the lateral command is zero when the cube is 0.8 cm off-centre along the finger axis), which explains the systematic descent offset; scaling the input would only shrink this bias by the scale factor while strongly perturbing the approach actions (mean |Δa| 0.1-0.18, a7 shifts), so a gain edit is not the right tool. The cleaner edit is to remove the set point itself: a bias on the perceived gripper_to_cube y (b0 += W0[:,8]·(−0.008/sd)), so the lateral command crosses zero at zero offset. With the training cube (tolerance ≥1 cm at any yaw) this was harmless, but for the 4.9 cm cube the tolerance at 45° yaw is only 0.54 cm, so the 0.8 cm bias is the dominant cause of the top collisions. I will test this bias edit on all phases (early, approach, onset, hover) and verify the zero crossing moves to ≈0 while the vertical/gripper commands stay essentially unchanged; large action changes outside the lateral command would argue against it.

```python
def shift_g2c_y(Wd_in, dy):
    out = dict(Wd_in); out['b0'] = Wd_in['b0'] + Wd_in['W0'][:,8]*(dy/sd[8]); return out
for dy in [-0.004, -0.008]:
    Wd = shift_g2c_y(W, dy)
    print('--- perceive g2c y shifted by %.3f ---' % dy)
    for n,O in sets2.items():
        A2 = act_w(Wd,O); A1 = base2[n]
        print('  %-16s mean|da|=%.4f max|da|=%.3f  vz %.5f->%.5f vy %+.5f->%+.5f vx %+.5f->%+.5f a7 %+.3f->%+.3f' % (n, np.abs(A2-A1).mean(), np.abs(A2-A1).max(), vz(A1).mean(), vz(A2).mean(), vxy(A1)[:,1].mean(), vxy(A2)[:,1].mean(), vxy(A1)[:,0].mean(), vxy(A2)[:,0].mean(), A1[:,7].mean(), A2[:,7].mean()))
    print('  y-response zero crossing check on descent states:')
    for gy in [-0.01,-0.005,0,0.005,0.01]:
        O2 = seg_o.copy(); O2[:,8]=gy; v=vxy(act_w(Wd,O2)); print('    g2c y=%+.3f -> vy=%+.5f' % (gy, v[:,1].mean()))
# what does the grasp jerk look like: eef y displacement from onset to onset+8 in training, vs onset offset
jerk = []
for i in range(100):
    t = dtr.t[i]
    if pd.isna(t): continue
    t=int(t); jerk.append(otr[i,min(t+8,499),46]-otr[i,t,46])
print('eef y displacement during closing (onset..+8): mean %+.4f sd %.4f' % (np.mean(jerk), np.std(jerk)))
```