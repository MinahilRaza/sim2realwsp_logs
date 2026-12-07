HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). The policy reads its own height proprioceptively against a fixed expected handle height, so it holds the pot about 2.8 cm too low for this pot's geometry; on approach, its saturated shoulder-driven descend-and-retract path passes over the wall with too little clearance and wedges.

Run 76 settles two design points.
- **Hold:** the vertical-only translation raises the hold command by +2.9/+4.6 mm/step, whereas the full translation gives only +1.4/+1.8, because its out-shift cancels most of the lift. So the hold fix should be the vertical component.
- **Clearance gate:** an ideal gated correction (de-saturating the shoulder when low over the pot with the gripper open) cuts robot1's wall-zone violations from 0.65 to 0.05, but robot0's only to 0.37-0.50. That gate needs a bilinear "inside the wall" test, so implementing it would mean repurposing ~12 active units, a costly fallback. And because the shoulder margin is saturated (~3 far, ~1 near, ~0 at the bar), no single offset or scale helps the far approach without breaking the near approach or the hold.

I will therefore first build the principled base edit exactly in W0/b0:
- a perceived vertical translation of each robot by −2.8 cm, via a constant joint shift dq_r = J6⁺·(0,0,−0.028,0,0,0) applied exactly to joint_pos and as a rotation of the cos/sin pairs,
- eef_pos z −2.8 cm, handle z −2.8 cm, pot z −1.4 cm, g2h unchanged.

This run computes dq_r and checks how constant its Cartesian effect J(q)·dq_r is across all recorded configurations. The check passes if the shift stays ≈ (0, 0, −2.8) cm within a few mm.

```python
print("clip_obs", NORM['clip_obs'], "epsilon", NORM['epsilon'])
DQ = {}
for r in (0,1):
    # nominal: median joint config over hold states (both grasped & success) in training
    qh = Otr[:, 150:][Ptr[:, 150:, 2] & Ptr[:, 150:, 3] & Ptr[:, 150:, 5]][:, cs[r][0]]
    qa = Otr[:, 15:35].reshape(-1,119)[:, cs[r][0]]
    qn = np.median(np.concatenate([qh[::5], qa]), 0)
    J = jac6(qn[None], r)[0]
    dq = np.linalg.pinv(J) @ np.array([0, 0, -0.028, 0, 0, 0]); DQ[r] = dq
    print(f"robot{r} nominal q {np.round(qn,3)}  dq (rad) {np.round(dq,4)}")
    for nm, Q in [('hold', qh), ('approach t15-35', qa), ('start t0', Otr[:, 0, cs[r][0]]), ('TARGET all t<120', Otg[:, :120].reshape(-1,119)[:, cs[r][0]])]:
        p0, R0 = fk(Q, r); p1, R1 = fk(Q + dq, r)
        d = (p1 - p0)*1000
        ang = np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', R0, R1)-1)/2, -1, 1)))
        print(f"    {nm:16s} shift (mm) median {np.round(np.median(d,0),1)}  p5 {np.round(np.percentile(d,5,0),1)} p95 {np.round(np.percentile(d,95,0),1)}  rot deg median {np.median(ang):.2f} max {ang.max():.2f}")
```