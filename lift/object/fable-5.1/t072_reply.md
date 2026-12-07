HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.5 cm constant bias along the finger axis because its lateral command blends a relative (gripper-to-cube) term with an absolute pull toward y ≈ −1.5 cm; the pull also anchors the arm while holding, so the robust fix is to rebalance the two pathways (halve the absolute pull, raise the relative gain moderately) and centre the constant bias with a finger-gated cube shift.

M1 (f=0.5, k=1.3, gated 2.2 mm) centres the descent (settle mean 0.0 cm, slope 0.17; estimated |offset| never above 0.66 cm versus 1.77 cm before, target max offset+extent 3.99 cm) while keeping hover intact (stiffness −0.007/−0.008 per cm with equilibrium 1.2–1.4 cm from the recorded hover position, hover lift command and gripper command equal to the base). Before saving I run the remaining side-effect battery on M1: per-phase action changes and saturation on train and target, lateral tracking during approach and early phases, recovery re-open decisions in the collision episode, and the extrapolation to cubes ±4 cm away; if these match the base except for the intended lateral tracking, I save M1 (replacing L04) and back it up.

```python
phase_report(M1, otr, atr, range(100), dtr, 'M1 vs original, train')
phase_report(M1, otg, atg, range(20), dtg, 'M1 vs original, target')
sm_=sat_by_phase(M1,otr,range(100),dtr)
for p in sb_: print('%-9s sat per joint base %s | M1 %s' % (p, sb_[p], sm_[p]))
Am=act_w(M1,Oap); Vm=vlat(Am)
print('approach corr(vy,g2c_y): base %.2f M1 %.2f ; vx/vz means base %+.4f/%+.4f M1 %+.4f/%+.4f' % (np.corrcoef(Vb[:,1],Oap[:,8])[0,1], np.corrcoef(Vm[:,1],Oap[:,8])[0,1], Vb[:,0].mean(), Vb[:,2].mean(), Vm[:,0].mean(), Vm[:,2].mean()))
Aem=act_w(M1,Oe_); Vem=vlat(Aem); print('early: corr(vy, cube_y) base %.2f M1 %.2f ; vz mean base %+.4f M1 %+.4f' % (np.corrcoef(Veb[:,1],Oe_[:,1])[0,1], np.corrcoef(Vem[:,1],Oe_[:,1])[0,1], Veb[:,2].mean(), Vem[:,2].mean()))
i=2
for t in [112,204,296]:
    seg=otg[i,t-2:t+6]; print('ep2 re-open t=%d: base %s | M1 %s' % (t, np.round(act_w(Wbase,seg)[:,7],2), np.round(act_w(M1,seg)[:,7],2)))
print('extrapolation (approach states, cube displaced in y): vy base | M1 ; sat frac base | M1')
for d in [-0.04,-0.02,0.02,0.04]:
    O2=Oap[::3].copy(); O2[:,1]+=d; O2[:,8]+=d; Ab=act_w(Wbase,O2); Al=act_w(M1,O2)
    print('  d=%+.2f: %+.4f | %+.4f ; %.3f | %.3f ; a7 %+.2f | %+.2f' % (d, vlat(Ab)[:,1].mean(), vlat(Al)[:,1].mean(), (np.abs(Ab[:,:7])>0.98).mean(), (np.abs(Al[:,:7])>0.98).mean(), Ab[:,7].mean(), Al[:,7].mean()))
dW = M1['W0']-Wbase['W0']; cc=np.where(np.abs(dW).max(0)>1e-9)[0]; print('changed columns', cc, 'max|dW|', np.round(np.abs(dW).max(0)[cc],3), 'max|db0| %.3f' % np.abs(M1['b0']-Wbase['b0']).max())
```