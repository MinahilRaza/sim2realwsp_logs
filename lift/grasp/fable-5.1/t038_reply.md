HYPOTHESIS: the policy's residual lateral offset at the close is a dynamic lag — it descends at saturated speed while the lateral servo trails in proportion to the distance to the cube, and the close is triggered by height rather than by lateral alignment; the soft training contact tolerated this, the stiff target contact turns it into wedges and off-centre pushes.

There are too few near-converged pre-grasp states (15) to analyse a static map, which itself indicates that the close happens while the gripper is still moving: the offset proportional to the cube displacement is then simply a lag. If so, the fix is to make the close (and the end of the descent) wait for lateral alignment. I will check (1) whether the lateral eef velocity at the close onset points toward the cube (still catching up), and (2) how the training policy's closing probability depends jointly on height and lateral offset for open fingers (2D table), to see whether the close is triggered by height alone; if yes, increasing the weight of the lateral-offset inputs in the gripper decision is the natural lever.

```python
rows=[]
for i in range(100):
    O=otr[i]; sep=O[:,56]-O[:,57]; tc=int(np.argmax((sep<0.075)&(np.arange(500)>60)))
    v = (O[tc+2,45:47]-O[tc-2,45:47])/4  # lateral eef velocity per step (m/step)
    off=O[tc,7:9]; u=off/np.linalg.norm(off)
    rows.append((np.dot(v,u)*1000, np.linalg.norm(off)*1000, O[tc,47]))
rows=np.array(rows); print(f'at close onset: lateral eef speed toward cube mean {rows[:,0].mean():.2f} mm/step (frac>0 {(rows[:,0]>0).mean():.2f}); offset mean {rows[:,1].mean():.1f} mm; eef z mean {rows[:,2].mean():.3f}')
# 2D table P(close | open fingers, cube on table) rows=eef z, cols=lateral offset
lat_tr = np.linalg.norm(Otr[:,7:9],axis=1)
mo = ontable & openf
zb=np.array([0.80,0.815,0.825,0.835,0.845,0.86,0.90]); lb=np.array([0,0.005,0.01,0.015,0.02,0.03,0.06])
print('P(a_grip>0 | open fingers) rows=eef z, cols=lateral offset')
print('            '+' '.join([f'[{a*1000:.0f},{b*1000:.0f})mm ' for a,b in zip(lb[:-1],lb[1:])]))
for lo,hi in zip(zb[:-1],zb[1:]):
    line=f'z[{lo:.3f},{hi:.3f})'
    for l0,l1 in zip(lb[:-1],lb[1:]):
        mm=mo&(Otr[:,47]>=lo)&(Otr[:,47]<hi)&(lat_tr>=l0)&(lat_tr<l1)
        line+=f' {(Atr[mm,7]>0).mean():.2f}({mm.sum():4d})' if mm.sum()>=5 else '    -      '
    print(line)
```