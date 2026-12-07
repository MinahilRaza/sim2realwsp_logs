HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller makes the policy's high-gain loop unstable (small-signal modes |λ| 1.12–1.36 at period 7–10). The arm wobbles and descends about 8 steps too early relative to its lateral convergence (xy error 26 mm versus 12 mm when 14 mm above the cube), so it pushes the cube, grasps badly and later drops it.

Two results matter for the choice. First, from t≈20 the wobbling joints need almost no action (mean |raw| 0.04–0.15 with K_q 20–80, i.e. 1–5 mrad tracking error). Roughly halving their gain only doubles a millimetre-scale lag and is safe. Second, scaling j1 much below j3 does bend the final approach: 3 steps after the trigger vz goes −2.07 → −0.50 and vx 0.79 → 2.22 mm/step. So j1 and j3 should be scaled together and mildly. A factor near 0.85 (about 1/1.2, the measured actuator ratio) keeps both saturated in the descent and restores the training speed. I now check stability and the trigger grid for that family with three wob gains and two j1/j3 leads.

```python
fam={}
for gw,gs,ts in [(.5,.85,.0453),(.45,.85,.0453),(.45,.85,.075),(.4,.85,.0453),(.4,.85,.075),(.4,.75,.0453)]:
    Wc=scale_rows(apply_lead(weights,mkP(ts=ts)),gv_(gw,gs,gs)); fam[(gw,gs,ts)]=Wc; rep(Wc,'wob %.2f j1/j3 %.2f lead j1/j3 %.4f'%(gw,gs,ts))
grid(fam[(.4,.85,.0453)],'wob .4 s .85 ts .0453'); grid(fam[(.4,.85,.075)],'wob .4 s .85 ts .075'); grid(fam[(.4,.75,.0453)],'wob .4 s .75')
```