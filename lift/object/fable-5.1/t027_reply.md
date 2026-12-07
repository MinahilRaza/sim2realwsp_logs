HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs lower in the fingers, and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube because the policy descends with a learned +0.8 cm set point offset along the finger axis that the 8 cm opening no longer tolerates for a 4.9 cm rotated cube.

The +0.8 cm lateral bias does centre the descent (zero crossing at 0) but the network entangles gripper_to_cube y with its lift command in the hold phase (hover vz drops from 0.00043 to −0.00004 and a7 rises), i.e. it would cost almost 1 cm of hover height and noticeably alter approach actions (mean |Δa| 0.14) — a real risk for a secondary failure mode. To decide whether a (possibly smaller) lateral edit is worth it, I will quantify its predicted benefit from the recorded approaches: using the finger-axis offset just before the fingertips reach the cube top (onset−5) in all 100 training episodes and the recorded relative yaws, I compute the fraction of approaches that would collide with a 2.45 cm cube (offset + half-extent > 4 cm) under lateral shifts of 0, +0.4 and +0.8 cm. If the reduction is small (a few percent of episodes, most of which recovered anyway), I will drop the lateral edit and concentrate on the hover fix.

```python
rows=[]
for i in range(100):
    t = dtr.t[i]
    if pd.isna(t): continue
    t = int(t); t0 = max(t-5, 0)
    fa = finger_axis(otr[i,t0,48:52]); u = fa[:2]/np.linalg.norm(fa[:2])
    g = otr[i,t0,7:10]; off_signed = np.dot(g[:2], u)     # along finger axis (~ -y)
    rel = np.radians(dtr.rel_deg[i]); ext = 0.0245*(np.cos(rel)+np.sin(rel)); ext_tr = hs_tr[i]*(np.cos(rel)+np.sin(rel))
    rows.append((off_signed, ext, ext_tr, u[1]))
rows = np.array(rows); off_s, ext, ext_tr, uy = rows.T
print('signed finger-axis offset at onset-5: mean %+.4f sd %.4f (u_y mean %.2f)' % (off_s.mean(), off_s.std(), uy.mean()))
for dy in [0.0, 0.004, 0.006, 0.008]:
    # shifting the eef by +dy in world y changes the offset along the finger axis by -dy*u_y... g2c = cube - eef, so g2c_y decreases by dy
    off_new = off_s - dy*uy
    coll = (np.abs(off_new) + ext > 0.04).mean(); coll_tr = (np.abs(off_new) + ext_tr > 0.04).mean()
    print('  world-y shift %+.3f: predicted collision fraction target-size cube %.2f | train-size %.2f | mean|off| %.4f' % (dy, coll, coll_tr, np.abs(off_new).mean()))
# relative yaw distribution check (uniform in 0..45?)
print('rel yaw deg quantiles:', np.quantile(dtr.rel_deg.dropna(), [0.1,0.5,0.9]).round(1))
```