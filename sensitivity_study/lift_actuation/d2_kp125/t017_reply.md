HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller makes the policy's high-gain loop unstable (small-signal modes |λ| 1.12–1.36 at period 7–10). The arm wobbles and descends about 8 steps too early relative to its lateral convergence (xy error 26 mm versus 12 mm when 14 mm above the cube), so it pushes the cube, grasps badly and later drops it.

The resting point of the still policy in the hold is z=0.861 (median) and 0.848 at minimum, above the 0.84 threshold, so calming the loop should not lose the lift. Caveat: the Newton residual is up to 0.49 for some episodes, so those equilibria are approximate. At matched height the target hand is laterally twice as far from the cube as in training. Joints 1 and 3 are saturated in the descent (raw j1 ≈ 2.3, j3 ≈ 1.3), so scaling j3 down while j1 stays saturated would bend the path. I need to see what each does in Cartesian space, then choose: slow the j1 descent near the cube and keep j3. For j1 and j3 the last action does persist (steady saturation), so a 0.104 s lead is the correct prediction for them. I test these per-joint leads and gains for stability.

```python
so=trs[:,70:85:3].reshape(-1,60); J=Jz(so).mean(0); print('J rows xyz, cols joints (pregrasp)\n',J)
print('j1 full: mm/step',J[:,1]*8.7,' j3 full',J[:,3]*8.7)
tau=lambda tw,ts: tw*wob+ts*st
def mkP(tw=.0453,ts=.104,gv=.1542,gc=0.): return Pmat(tau(tw,ts),st+wob*gv,o1*0,st+wob*gc,ref)[0]
P_pj=mkP()
def gv_(gw,g1,g3): 
    g=wob*gw; g[1]=g1; g[3]=g3; return g
rep(apply_lead(weights,P_pj),'per-joint lead, gain 1',False)
rep(scale_rows(apply_lead(weights,P_pj),gv_(.4,.6,.85)),'per-joint lead; gains wob .4, j1 .6, j3 .85')
rep(scale_rows(apply_lead(weights,P_pj),gv_(.4,.6,.6)),'per-joint lead; gains wob .4, j1 .6, j3 .6')
rep(scale_rows(apply_lead(weights,P_cut),gv_(.4,.6,.85)),'uniform lead+cut; gains wob .4, j1 .6, j3 .85')
rep(scale_rows(apply_lead(weights,mkP(ts=.0453,gv=.4)),gv_(.4,.6,.85)),'uniform lead, half v cut; gains wob .4, j1 .6, j3 .85')
rep(scale_rows(weights,gv_(.4,.6,.85)),'no lead/cut; gains wob .4, j1 .6, j3 .85')
```