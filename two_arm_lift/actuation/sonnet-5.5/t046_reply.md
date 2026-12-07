HYPOTHESIS: The target robot0 joint impedance controller has about half the damping. In the free‑reach window, joints 0, 1, 2, 3 and 5 go from zeta ≈ 1.02–1.07 to 0.51–0.59, about half. The wrist joints 4 and 6 drop less, 1.30→0.94 and 1.45→1.11. The result is that robot0 overshoots its handle and the grasp fails.

Per‑joint fits show robot1 unchanged on every joint and robot0 changed on every joint. Joints 0–3 and 5 match the uniform halving behind the −1.93·v compensation. The wrist joints lose only about 0.35 of zeta instead of 0.5. A plausible reason is passive joint damping or friction, which the halved controller term does not scale. Their fits are noisier, with residuals of 0.010 and 0.034 against signal standard deviations of 0.08 and 0.06. The hold window is contaminated by contact and pinned at the grid edge, so I am not using it.

To decide whether joint‑specific compensation is justified, I will regress directly v_{t+1} = A·v + B·a per joint and environment, which is the exact one‑step form of the discretised controller. From that I derive the matching compensation, s_j = B_tr/B_tg and c_j = (A_tr − A_tg)/B_tg, with bootstrap intervals over episodes. If c_4 and c_6 are reliably smaller in magnitude than −1.93 while the other joints sit near s = 0.85 and c = −1.93, I will use per‑joint gains. If their intervals overlap −1.93, uniform compensation stays.

```python
rng = np.random.default_rng(0)
def reg(obs, act, j, t0=0, t1=15):
    v = obs[:, t0:t1, 40+j].ravel(); a = act[:, t0:t1, j].ravel(); vn = obs[:, t0+1:t1+1, 40+j].ravel()
    X_ = np.stack([v, a], 1); co, *_ = np.linalg.lstsq(X_, vn, rcond=None); return co
def comp(otr, atr, otg, atg, j):
    Atr, Btr = reg(otr, atr, j); Atg, Btg = reg(otg, atg, j)
    return Atr, Btr, Atg, Btg, Btr/Btg, (Atr-Atg)/Btg
print('model (zeta 1.05 -> 0.525): E11 tr %.3f tg %.3f, 0.05*E12 tr %.4f tg %.4f' % (disc(50,1.05)[1,1], disc(50,0.525)[1,1], 0.05*disc(50,1.05)[1,2], 0.05*disc(50,0.525)[1,2]))
otr, atr = tr['obs'], tr['actions']; otg, atg = tg['obs'], tg['actions']
for j in range(7):
    base_ = comp(otr, atr, otg, atg, j)
    bs = []
    for b in range(200):
        i1 = rng.integers(0, 100, 100); i2 = rng.integers(0, 20, 20)
        bs.append(comp(otr[i1], atr[i1], otg[i2], atg[i2], j)[4:])
    bs = np.array(bs)
    print('j%d A_tr %.3f B_tr %.4f | A_tg %.3f B_tg %.4f | s %.3f [%.3f,%.3f]  c %.2f [%.2f,%.2f]' % (j, *base_[:4], base_[4], *np.percentile(bs[:,0],[5,95]), base_[5], *np.percentile(bs[:,1],[5,95])))
```