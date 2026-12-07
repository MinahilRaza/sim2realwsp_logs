HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on its main joints, s ≈ 0.85–0.86 and c ≈ −1.8 to −2.1 for joints 0, 1, 2, 3 and 5. The loss is smaller on wrist joint 4 (s 0.92, c −1.35 [−1.56, −1.16]). The result is that robot0 overshoots its handle and the grasp fails.

The direct per‑joint regression confirms that a uniform s = 0.851, c = −1.93 matches joints 0–3 and 5 within their bootstrap intervals. Joint 4 clearly needs weaker compensation: G1's −1.93 over‑damps it by about 40 %. Joint 6 gives an implausible result. Its action gain B falls in the target (0.056 vs 0.071) while its velocity persistence A rises (0.62 vs 0.38), so s = 1.28 and c = −4.3 with a very wide interval. That points to a nonlinearity, such as friction, a joint limit or saturation, or too little excitation, rather than a clean controller change. Before choosing a gain for joint 6, I will look at its raw time series in a few matched train and target episodes for steps 0–30. I will also compute what the disc model predicts for its zeta pairs (1.30→0.94 for joint 4, 1.45→1.11 for joint 6). If joint 6 shows clean linear motion, I take the regression. If it shows limit or friction artefacts, I will fall back to the model‑based gain.

```python
def sc_from_z(ztr, ztg):
    Etr = disc(50, ztr); Etg = disc(50, ztg)
    return Etr[1,2]/Etg[1,2], (Etr[1,1]-Etg[1,1])/(0.05*Etg[1,2])
for ztr_, ztg_ in [(1.05,0.525),(1.30,0.94),(1.45,1.11),(1.30,0.80),(1.45,0.95)]:
    print('zeta %.2f->%.2f  s %.3f c %.2f' % (ztr_, ztg_, *sc_from_z(ztr_, ztg_)))
print('joint6 ranges: q tr', otr[:,:,25].min().round(3), otr[:,:,25].max().round(3), 'tg', otg[:,:,25].min().round(3), otg[:,:,25].max().round(3))
for e_ in [0, 5, 7]:
    print('ep', e_)
    print(' tr a6', atr[e_, :24, 6].round(2)); print(' tr v6', otr[e_, 1:25, 46].round(3))
    print(' tg a6', atg[e_, :24, 6].round(2)); print(' tg v6', otg[e_, 1:25, 46].round(3))
# residual structure of joint 6 under zeta model in target
Ed = disc(50, 0.6); v = otg[:, :15, 46]; a_ = atg[:, :15, 6]; vn = otg[:, 1:16, 46]
print('frac |a6|>=0.999 tr', (np.abs(atr[:, :15, 6]) > 0.999).mean().round(3), 'tg', (np.abs(atg[:, :15, 6]) > 0.999).mean().round(3))
print('joint6 v std steps0-15 tr %.3f tg %.3f, a std tr %.3f tg %.3f' % (otr[:,1:16,46].std(), otg[:,1:16,46].std(), atr[:,:15,6].std(), atg[:,:15,6].std()))
```