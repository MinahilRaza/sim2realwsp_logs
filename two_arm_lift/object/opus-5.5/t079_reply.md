HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). The policy reads its own height proprioceptively against a fixed expected handle height, so it holds the pot ~2.8 cm too low for this pot's geometry; on approach, its saturated shoulder-driven path passes over the wall with too little clearance and wedges.

Run 78 shows that the in-plane (joints 2/4/6) shift works well for robot0: −27 to −28 mm in the hold, −24 mm on approach and at the start, ≤ 5 mm horizontal leakage, < 1.2° rotation. For robot1, the median hold pose has the elbow near its limit (q4 = −2.99), which makes the planar solve ill-conditioned: −27 mm in the hold but −43 mm on approach. Robot1 holds in a quite different posture than robot0 (q2 −0.23 vs +0.29). I will compare three analytic nominal choices for robot1 by the uniformity of the realized vertical shift across phases (no fitting):
- planar at the median pose over approach and hold,
- planar at the median over the whole episode,
- 6-D pseudo-inverse at the hold median.

I keep the one whose hold shift is closest to −28 mm while the approach shift stays within ~−20..−35 mm. Robot0 keeps its planar hold-nominal solution.

```python
def shift_report(dq, r, label):
    qh = Otr[:, 150:][Ptr[:, 150:, 2] & Ptr[:, 150:, 3] & Ptr[:, 150:, 5]][:, cs[r][0]]
    qht = Otg[:, 150:][Ptg[:, 150:, 2] & Ptg[:, 150:, 3] & Ptg[:, 150:, 5]][:, cs[r][0]]
    out = []
    for nm, Q in [('hold', qh), ('TGT hold', qht), ('appr15-35', Otr[:, 15:35].reshape(-1,119)[:, cs[r][0]]), ('start', Otr[:, 0, cs[r][0]]), ('TGT t<120', Otg[:, :120].reshape(-1,119)[:, cs[r][0]])]:
        p0, R0 = fk(Q, r); p1, R1 = fk(Q + dq, r); d = (p1 - p0)*1000
        out.append(f"{nm} z {np.median(d[:,2]):6.1f} (p5 {np.percentile(d[:,2],5):6.1f}, p95 {np.percentile(d[:,2],95):6.1f}) |xy| {np.median(np.linalg.norm(d[:,:2],axis=1)):4.1f}")
    print(f"{label}: dq {np.round(dq,4)}\n     " + "\n     ".join(out))
r = 1
qh1 = Otr[:, 150:][Ptr[:, 150:, 2] & Ptr[:, 150:, 3] & Ptr[:, 150:, 5]][:, cs[r][0]]
qa1 = Otr[:, 15:35].reshape(-1,119)[:, cs[r][0]]
qall1 = Otr.reshape(-1,119)[::5, cs[r][0]]
cands = {'planar@median(appr+hold)': planar_dq(np.median(np.concatenate([qa1, qh1[::5]]),0), 1),
         'planar@median(all)': planar_dq(np.median(qall1,0), 1),
         '6D pinv@hold median': np.linalg.pinv(jac6(np.median(qh1,0)[None], 1)[0]) @ np.array([0,0,-0.028,0,0,0])}
for k, v in cands.items(): shift_report(v, 1, "robot1 " + k)
shift_report(DQ2[0], 0, "robot0 planar@hold median (chosen)")
print("robot1 q4 distribution: hold p10/50/90", np.round(np.percentile(qh1[:,3],[10,50,90]),3), " approach", np.round(np.percentile(qa1[:,3],[10,50,90]),3))
```