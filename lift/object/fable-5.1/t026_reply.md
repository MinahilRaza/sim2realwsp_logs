HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs lower in the fingers, and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube because the policy descends with a learned +0.8 cm set point offset along the finger axis that the 8 cm opening no longer tolerates for a 4.9 cm rotated cube.

I applied the lateral bias with the wrong sign: shifting the perceived y by −0.8 cm moved the zero crossing out to +1.6 cm; to make the policy centre the cube, the perceived gripper_to_cube y must be shifted by +0.8 cm so that a true offset of zero looks like its preferred +0.8 cm. The side effects of the ±0.8 cm shift were not negligible in the hover (vertical command and a7 changed), so I will evaluate +0.4 and +0.8 cm on all phases and check the zero crossing moves toward 0, the gripper command at onset stays similar, and the hover changes stay small; if the hover side effects are large, a smaller shift or no lateral edit is preferable.

```python
for dy in [+0.004, +0.008]:
    Wd = shift_g2c_y(W, dy)
    print('--- perceive g2c y shifted by %+.3f ---' % dy)
    for n,O in sets2.items():
        A2 = act_w(Wd,O); A1 = base2[n]
        print('  %-16s mean|da|=%.4f max|da|=%.3f  vz %.5f->%.5f vy %+.5f->%+.5f vx %+.5f->%+.5f a7 %+.3f->%+.3f' % (n, np.abs(A2-A1).mean(), np.abs(A2-A1).max(), vz(A1).mean(), vz(A2).mean(), vxy(A1)[:,1].mean(), vxy(A2)[:,1].mean(), vxy(A1)[:,0].mean(), vxy(A2)[:,0].mean(), A1[:,7].mean(), A2[:,7].mean()))
    print('  y-response on descent states:')
    for gy in [-0.01,-0.005,0,0.005,0.01,0.015]:
        O2 = seg_o.copy(); O2[:,8]=gy; v=vxy(act_w(Wd,O2)); print('    g2c y=%+.3f -> vy=%+.5f' % (gy, v[:,1].mean()))
# hover y-response of original: does the policy regulate g2c y during hold?
print('original hover y-response (target hover states):')
for gy in [-0.01,-0.005,0,0.005,0.01]:
    O2 = O_hover_tg.copy(); O2[:,8]=gy; v=vxy(act(O2)); print('    g2c y=%+.3f -> vy=%+.5f vz=%.5f a7=%+.2f' % (gy, v[:,1].mean(), vz(act(O2)).mean(), act(O2)[:,7].mean()))
```