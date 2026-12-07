HYPOTHESIS: The target pot's body is larger (half-size ≈0.084 vs 0.07 m: centre +1.4 cm, handles/rim +2.8 cm and +1.4 cm further out). This causes two problems. First, the policy's approach, calibrated to the training geometry, jams the open grippers against the handle loop, so there is no grasp. Second, when it does grasp, it holds the handles at roughly the training absolute height, so the taller pot's bottom hangs 2.8 cm lower and ends only ~10–12 cm up, at the edge of the 10 cm success threshold.

The lift data shows that target successes hold the pot centre at about the same absolute height as training (≈1.0 m). Because the bottom is now 8.4 cm below the centre, final bottom heights are 10.4–15.4 cm in target versus a median of 14.3 cm in training. Seed 11 actually failed with the pot held at 9.7 cm, so the hold height is a second failure mode. Lift rate and hold height look normal, so there is no evidence of a big mass change. A principled fix would make each arm perceive the scene translated by its own handle's displacement Δ_r (+2.8 cm up, +1.4 cm outward). Robot-local geometry then matches training exactly, and the learned approach and hold would both shift with the handle. To test candidate fixes offline beyond single forward passes, I'll build a free-space joint dynamics model fitted to the recorded data, a model of the robot and not of the policy. I'll validate it by replaying the original policy closed-loop on the model and comparing against the recorded early trajectories. First I'm writing notes.

```python
notes = """# NOTES (session 1)
## Findings
- Step 0: robot state identical train vs target (same seed); pot_quat identical. pot_pos z +0.014 (0.870->0.884), handles z +0.028,
  handle separation 0.310 -> 0.338 (each handle 1.4 cm further out), midpoint unchanged => pot body half-size 0.07 -> ~0.084 (20% bigger), handle length unchanged, handles at rim height.
- Target failures: grippers never close (a7/a15 stay -0.5..-1); grip site parks at (out -5, lat ~0, up +2) cm rel. handle bar in pot frame; 
  policy keeps commanding out (+18mm/step target offset) and down (-14) but actual motion ~0 => physically jammed on handle loop/rim.
  Approach is ~absolute: at step 20 eef ~same abs. position as training (only +1.3 cm higher).
- Lift: target successes hold pot centre at ~1.0 m abs (like training), but bottom is 8.4 cm below centre -> bottom 10-15 cm, seed 11 failed at 9.7 cm. Hold height = 2nd failure mode.
- FK model (Craig DH, base yaw +-pi/2, base (0,-+0.56,0.912), tool 0.2035) reproduces eef_pos to 0.04 mm median.
## Plan
- Fix idea A: per-robot perceived translation by -Delta_r (objects + own eef/joints) so local geometry = training.
"""
open('/work/notes.md','w').write(notes)
# free-space joint dynamics model: dq_{t+1} = alpha*dq_t + beta*a_t per joint, fit on steps 1-14 of training
O_ = tr['obs']; A_r = tr['actions']
for r in [0,1]:
    q = O_[:, :, 19+50*r:26+50*r]; a = A_r[:, :, 8*r:8*r+7]
    dq = np.diff(q, axis=1)  # dq[t] = q[t+1]-q[t]
    coefs=[]
    for j in range(7):
        y = dq[:, 1:14, j].ravel(); X = np.stack([dq[:, 0:13, j].ravel(), a[:, 1:14, j].ravel(), np.ones_like(y)],1)
        c, *_ = np.linalg.lstsq(X, y, rcond=None); coefs.append(c)
        pred = X@c
        print(r, j, c.round(4), 'R2', (1-((y-pred)**2).mean()/y.var()).round(3))
```