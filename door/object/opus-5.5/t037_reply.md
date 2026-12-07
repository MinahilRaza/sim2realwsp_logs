HYPOTHESIS: Near-frictionless gripper–handle contact in the target. The network's own finger-opening regulator (gripper output vs gripper_qpos) settles around ~2 cm on target turning states. Without friction that is too narrow to keep the lever between the fingers, so the lever is squeezed out, the hand slides off, and the finger-gated turning push collapses.

Set-point analysis: shifting the gripper output by −0.4 raises the turning set point from 2.0 to 3.2 cm in target states, and from 3.2 to 4.0 cm in training, where the fingers are blocked at ~3.4 cm anyway. Pulling stays mostly clamping (median set point 0–0.4 cm, 75th percentile 1.7–1.9 cm, below the ~2.45 cm lever clamp width). The approach phase is affected, though: median set point 0.1 → 1.7 cm, so the fingers would be less closed before contact. Before committing, I need evidence from the target rollouts themselves that wider fingers during turning help in the target dynamics (closed-loop: the network's own reaction included). I'll bin target turning-phase steps by finger opening and compare the per-step change in handle angle, radial and axial drift of the hand on the lever, and the commanded push. Wider-finger bins showing faster turning and less outward drift would support the gripper recalibration.

```python
rows=[]
for e in range(20):
    L=eef_in_lever(O_tg,e)[0]; vc,_=cmd_actual(O_tg,A_tg,e); ph=phases(O_tg)[e]
    for t in range(first[e],498):
        if ph[t]==1 and L[t,0]<0.135:
            rows.append([O_tg[e,t,60],O_tg[e,t+1,13]-O_tg[e,t,13],(L[t+1,0]-L[t,0])*1000,(L[t+1,2]-L[t,2])*1000,*(vc[t]*1000),O_tg[e,t,13]])
R=np.array(rows)
print('target turning, hand on lever (rad<13.5cm), n',len(R))
for lo,hi in [(0,0.015),(0.015,0.02),(0.02,0.025),(0.025,0.03),(0.03,0.035),(0.035,0.045)]:
    m=(R[:,0]>=lo)&(R[:,0]<hi)
    if m.sum()>10: print('fing [%.3f,%.3f) n %4d  dhq %.4f  drad %+.3f mm  dax %+.3f mm | Frad %6.1f Ftang %6.1f Fax %6.1f | hq mean %.2f'%(lo,hi,m.sum(),R[m,1].mean(),R[m,2].mean(),R[m,3].mean(),*R[m,4:7].mean(0),R[m,7].mean()))
```