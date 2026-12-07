HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs lower in the fingers, and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube because the descent carries a lateral offset along the finger axis that the 8 cm opening no longer tolerates for a 4.9 cm rotated cube.

The perceive-lower effect is robust to the choice of posture direction (the policy's own lift-path direction, joints 2/4 dominated like the Jacobian's, gives the same hover boost 0.00128 vs 0.00125 with similar side effects), and the fundamentally different alternative — scaling the arm output rows by 1.5-2 — is predicted to lift the hover by only 0.2-0.35 cm (eps 10/15 stay at ≈0.841 m) while saturating many more actions, so the saved A+B+D edit is clearly preferable. Now I revisit the secondary collision mode with the saved candidate as the base: I will evaluate adding (i) a 1.5× gain on the gripper_to_cube y input, (ii) a +0.4 cm perceived-y bias, (iii) both, checking on all phases that the gripper command never turns positive during the approach, how much joint-3 saturation increases, the lateral zero crossing/slope on descent states, and the grasp-onset timing; only an option with a clean lateral effect and no sign flips in a7/vz would be worth adding.

```python
opts = {'cand':cand, 'cand+gainY1.5':scale_y(cand,1.5), 'cand+biasY+0.4':shift_g2c_y(cand,0.004), 'cand+gain1.5+bias0.3':shift_g2c_y(scale_y(cand,1.5),0.003)}
for name,Wd in opts.items():
    print('=== %s ===' % name)
    for n in ['early (t<20)','train approach','onset','train hover','target hover']:
        O=sets2[n]; A1=base2[n]; A2=act_w(Wd,O)
        print('  %-15s |da|=%.3f max %.2f | vz %.5f->%.5f vx %+.5f->%+.5f | a7 %+.3f->%+.3f  a7>0 frac %.3f->%.3f | sat a2 %.2f->%.2f' % (
            n, np.abs(A2-A1).mean(), np.abs(A2-A1).max(), vz(A1).mean(), vz(A2).mean(), vxy(A1)[:,0].mean(), vxy(A2)[:,0].mean(), A1[:,7].mean(), A2[:,7].mean(), (A1[:,7]>0).mean(), (A2[:,7]>0).mean(), (np.abs(A1[:,2])>0.99).mean(), (np.abs(A2[:,2])>0.99).mean()))
    ys=[]; 
    for gy in [-0.01,0,0.01]:
        O2=seg_o.copy(); O2[:,8]=gy; ys.append(vxy(act_w(Wd,O2))[:,1].mean())
    zc = -ys[1]/((ys[2]-ys[0])/0.02)
    print('  descent y-response: vy at -1,0,+1 cm = %s ; slope %.4f/m ; zero crossing %+.4f m' % (np.round(ys,5), (ys[2]-ys[0])/0.02, zc))
    d_on=[]
    for i in range(100):
        t1,t2 = onset_step(act(otr[i])), onset_step(act_w(Wd,otr[i]))
        if t1 is not None and t2 is not None: d_on.append(t2-t1)
    print('  onset shift vs orig: mean %+.2f min %d max %d' % (np.mean(d_on), min(d_on), max(d_on)))
```