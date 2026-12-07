HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). The policy reads its own height proprioceptively against a fixed expected handle height, so it holds the pot ~2.8 cm too low for this pot's geometry; on approach, its saturated shoulder-driven path passes over the wall with too little clearance and wedges.

Run 77 shows that a constant joint shift from the full 6-D pseudo-inverse at one mixed nominal pose gives a vertical shift of −25 to −30 mm for robot0 in all phases. For robot1, though, it gives only −17 mm median (p5 −35) in the hold, with up to 9 mm of horizontal leakage, because it uses the out-of-plane joints (1, 3, 5, 7), whose effect depends on the configuration. A vertical eef translation with fixed orientation is physically a motion in the arm's own plane, done by the pitch joints 2, 4 and 6. Its effect is invariant to base yaw (joint 1) and nearly invariant to the other rotations. So I will compute dq from joints 2/4/6 only, solving for (Δz = −2.8 cm, in-plane horizontal 0, pitch 0) at the median hold configuration of each robot, and re-check the realized shift across all recorded states. Success means a ≈ −28 mm vertical shift with ≤ 3 mm spread in every phase and both robots.

```python
def planar_dq(qn, r, dz=-0.028):
    J = jac6(qn[None], r)[0]                       # rows: x,y,z, wx,wy,wz
    p, Rm = fk(qn[None], r); bp, _ = BASE[r]
    rad = (p[0] - bp)[:2]; rad = rad/np.linalg.norm(rad)              # horizontal radial direction of arm plane
    perp = np.array([-rad[1], rad[0], 0.0])                            # axis normal to arm plane (pitch axis)
    rows = np.stack([np.r_[rad, 0, 0, 0, 0] @ np.eye(6), [0,0,1,0,0,0], np.r_[0,0,0, perp]])   # radial pos, z pos, pitch rot
    Jr = rows @ J                                  # (3,7)
    idx = [1, 3, 5]
    sol = np.linalg.solve(Jr[:, idx], np.array([0.0, dz, 0.0]))
    dq = np.zeros(7); dq[idx] = sol; return dq
DQ2 = {}
for r in (0,1):
    qh = Otr[:, 150:][Ptr[:, 150:, 2] & Ptr[:, 150:, 3] & Ptr[:, 150:, 5]][:, cs[r][0]]
    qn = np.median(qh, 0); dq = planar_dq(qn, r); DQ2[r] = dq
    print(f"robot{r} nominal(hold) q {np.round(qn,3)}  dq246 (rad) {np.round(dq,4)}")
    qa = Otr[:, 15:35].reshape(-1,119)[:, cs[r][0]]
    for nm, Q in [('hold', qh), ('approach t15-35', qa), ('start t0', Otr[:, 0, cs[r][0]]), ('TARGET all t<120', Otg[:, :120].reshape(-1,119)[:, cs[r][0]]),
                  ('TARGET hold', Otg[:, 150:][Ptg[:, 150:, 2] & Ptg[:, 150:, 3] & Ptg[:, 150:, 5]][:, cs[r][0]])]:
        p0, R0 = fk(Q, r); p1, R1 = fk(Q + dq, r); d = (p1 - p0)*1000
        ang = np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', R0, R1)-1)/2, -1, 1)))
        print(f"    {nm:16s} shift (mm) median {np.round(np.median(d,0),1)}  p5 {np.round(np.percentile(d,5,0),1)} p95 {np.round(np.percentile(d,95,0),1)}  rot deg median {np.median(ang):.2f} max {ang.max():.2f}")
```