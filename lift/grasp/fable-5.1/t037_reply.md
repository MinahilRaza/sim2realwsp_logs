HYPOTHESIS: the policy's lateral targeting is a shrunken map (final gripper x ≈ 0.57·cube x, y ≈ 0.68·cube y − 4 mm, residual std 1–6 mm), i.e. it systematically under-reaches off-centre cubes; the soft training contact tolerated this, the stiff target contact turns it into wedges and off-centre pushes, so amplifying the perceived cube displacement should correct it.

The final offset is a near-deterministic linear function of the cube position (slopes 0.43/0.32, residual std 5.8/1.3 mm) in both environments, so the imprecision is a learned gain deficit, not noise. Scaling the cube_pos x/y input columns raises the toward-cube command in late approach (3.0 → 3.8 mm per 4 steps at k = 1.6) but also raises the fraction of closing commands there, which I must understand before adopting it. I will analyse the near-converged pre-grasp states (fingers open, z < 0.84, small joint velocity): at baseline the policy should be roughly stationary with the residual offset; with k = 1.3–1.7 it should push toward the cube in proportion to the cube displacement; and I will break down the closing probability by current offset magnitude to see whether the extra closing occurs at small offsets (harmless: it would close once nearly centred) or at large offsets (harmful).

```python
m_conv = ontable & openf & (Otr[:,47]<0.84) & (np.abs(Otr[:,31:38]).max(1)<0.08)
idx=np.where(m_conv)[0]; Oc=Otr[idx]; offc=Oc[:,7:9]; nrm=np.linalg.norm(offc,axis=1); uc=offc/np.maximum(nrm[:,None],1e-6)
print('near-converged pre-grasp states n=',len(idx),' mean offset', offc.mean(0).round(4), ' mean |offset|', nrm.mean().round(4))
bins=[0,0.008,0.012,0.016,0.03]
for k in [1.0,1.3,1.5,1.7]:
    Wd=scale_cols_cur([0,1],k); a=policy_act(Wd,Oc); cmd=eef_cmd(a)[:,:2]; proj=(cmd*uc).sum(1)
    line=f'k={k}: toward-cube {proj.mean():.2f}mm; by |offset| bin P(close)/toward: '
    for lo,hi in zip(bins[:-1],bins[1:]):
        mm=(nrm>=lo)&(nrm<hi); line+=f' [{lo:.3f},{hi:.3f}) n={mm.sum()} P={ (a[mm,7]>0).mean():.2f} tw={proj[mm].mean():.2f} |'
    print(line)
# does the x command correlate with the x offset (gain)? regress toward-cube cmd x on offset x per k
for k in [1.0,1.5]:
    Wd=scale_cols_cur([0,1],k); a=policy_act(Wd,Oc); cmd=eef_cmd(a)[:,:2]
    bx=np.polyfit(offc[:,0],cmd[:,0],1); by=np.polyfit(offc[:,1],cmd[:,1],1)
    print(f'k={k}: cmd_x = {bx[1]:.2f} + {bx[0]/1000:.3f}*offset_x[mm]... slope(mm/mm per 4 steps) x {bx[0]/1000:.3f}  y {by[0]/1000:.3f}; intercepts x {bx[1]:.2f} y {by[1]:.2f}')
```