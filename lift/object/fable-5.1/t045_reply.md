HYPOTHESIS: The target cube is larger (half side ~2.4–2.5 cm vs 2.0–2.2 cm) and heavier, so (1) the policy's untrained response to the wider/asymmetric finger readings plus impedance sag lets the held cube drift below the 4 cm threshold, and (2) the policy's lateral descent offset along the finger axis makes fingers land on top of the bigger cube in some approaches.

The gripper yaw is fixed (−86.3° ± 0.5°, uncorrelated with cube yaw), so the finger axis is essentially world −y and the policy never aligns to the cube; collisions happened in exactly the four target episodes with the largest finger-axis offset (|off_f| = 1.40–1.54 cm, all at |rel yaw| 20–40° → half-extent 3.1–3.4 cm, sum ≥ 4.6 cm), while all episodes with |off_f| ≤ 0.85 cm grasped cleanly even at 45° yaw (sum ≤ 3.9 cm). So the lever is the spread of the lateral offset (mean −0.5 cm, sd 0.65 cm), not just its mean. Next I check what determines the per-episode offset in the 100 training episodes (cube x/y position, yaw, arm noise): if it is a proportional tracking error in the cube position (steady-state error of the lateral loop), a perception-gain edit on the lateral cube-position inputs would be the principled fix; if it is a constant bias, a perceived-position shift would be.

```python
tr = T2[T2.env=='train'].copy()
cube_on = np.array([otr[i,int(t),0:2] for i,t in zip(tr.ep, tr.t)])
cube0 = np.array([otr[i,0,0:2] for i in tr.ep])
eef0 = np.array([otr[i,0,45:47] for i in tr.ep])
tr['cx']=cube_on[:,0]; tr['cy']=cube_on[:,1]; tr['cx0']=cube0[:,0]; tr['cy0']=cube0[:,1]
tr['ex0']=eef0[:,0]; tr['ey0']=eef0[:,1]
for c in ['cx','cy','cx0','cy0','ex0','ey0','rel','hs']:
    print('corr(off_f, %s) = %+.2f   corr(off_p, %s) = %+.2f' % (c, np.corrcoef(tr.off_f, tr[c])[0,1], c, np.corrcoef(tr.off_p, tr[c])[0,1]))
# linear fit of off_f on cube position (descriptive model of the data, not weights)
Xf = np.c_[np.ones(len(tr)), tr.cx-tr.cx.mean(), tr.cy-tr.cy.mean()]
coef, res, _, _ = np.linalg.lstsq(Xf, tr.off_f, rcond=None)
pred = Xf@coef; print('off_f = %.4f + %.3f*(cx-mean) + %.3f*(cy-mean); resid sd %.4f (raw sd %.4f)' % (coef[0],coef[1],coef[2], (tr.off_f-pred).std(), tr.off_f.std()))
print('cube x range', tr.cx.min(), tr.cx.max(), ' y range', tr.cy.min(), tr.cy.max())
print('collision eps train (g2cz_on < -0.025):', tr[tr.g2cz_on<-0.025][['ep','succ','off_f','off_p','rel','ext','cx','cy','g2cz_on']].round(4).to_string(index=False))
print('train failures:', tr[~tr.succ][['ep','off_f','off_p','rel','ext','cx','cy','g2cz_on']].round(4).to_string(index=False))
```