HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.5 cm constant bias along the finger axis because its lateral command blends a relative (gripper-to-cube) term with an absolute pull toward y ≈ −1.5 cm; the pull also anchors the arm while holding, so the robust fix is to rebalance the two pathways (halve the absolute pull, raise the relative gain moderately) and centre the constant bias with a finger-gated cube shift.

M1 reproduces the intended lateral tracking (approach vy–g2c_y corr 0.69, early 0.67) with descent speed, hover lift and recovery decisions preserved, but two details need checking before saving: the approach-phase gripper command shifts toward closing (mean a7 −0.63→−0.54, 4 % of approach states with a7>0 instead of 0 %), which could partially close the fingers before arrival if free fingers respond to small positive commands, and joint-2 saturation in the approach segment rises to ~10 %. I will locate when the a7>0 approach states occur (steps before grasp onset), compare M0 (no gate) and M1, measure from the data how free fingers respond to the magnitude of a7, and compare joint-2 saturation of M0/M1 on identical approach states.

```python
# timing of a7>0 approach states
rows=[]
for lab,Wd in [('base',Wbase),('M0',M0),('M1',M1)]:
    tt=[]; vals=[]
    for i,t in zip(tr.ep,tr.t):
        t=int(t); seg=otr[i,20:t-5]; a=act_w(Wd,seg)[:,7]; pos=np.where(a>0)[0]
        tt += list((t-5) - (20+pos)); vals += list(a[pos])
    tt=np.array(tt); vals=np.array(vals)
    print('%-5s approach a7>0 states: n=%d (%.1f%%) | steps before onset: p10 %s median %s max %s | a7 values median %.2f p90 %.2f' % (lab, len(tt), 100*len(tt)/len(Oap), np.percentile(tt,10) if len(tt) else '-', np.median(tt) if len(tt) else '-', tt.max() if len(tt) else '-', np.median(vals) if len(vals) else 0, np.percentile(vals,90) if len(vals) else 0))
# finger response to a7 magnitude when fingers are free (not holding, far from cube top)
qd_tr = (otr[:,:,56]-otr[:,:,57])/2; dqd_tr = qd_tr[:,1:]-qd_tr[:,:-1]; a7tr = atr[:,:-1,7]
free = (otr[:,:-1,2] < 0.83) & (np.linalg.norm(otr[:,:-1,7:10],axis=2) > 0.03)
for lo,hi in [(-1.0,-0.6),(-0.6,-0.2),(-0.2,0.0),(0.0,0.2),(0.2,0.6),(0.6,1.01)]:
    m = free & (a7tr>=lo) & (a7tr<hi) & (qd_tr[:,:-1]>0.005) & (qd_tr[:,:-1]<0.0395)
    if m.sum()>10: print('  free fingers, a7 in [%+.1f,%+.1f): n=%5d  d(half-opening)/step mean %+.5f' % (lo,hi,m.sum(), dqd_tr[m].mean()))
m = free & (a7tr>0) & (qd_tr[:,:-1]>0.0395); print('  free fingers fully open, a7>0: n=%d d/step %+.5f' % (m.sum(), dqd_tr[m].mean() if m.sum() else np.nan))
# joint-2 saturation on identical approach states
for lab,Wd in [('base',Wbase),('M0',M0),('M1',M1)]:
    A2=act_w(Wd,Oap); print('%-5s Oap saturation per joint: %s' % (lab, np.round((np.abs(A2[:,:7])>0.98).mean(0),3)))
```