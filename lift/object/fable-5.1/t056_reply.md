HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull and the bias should centre the descent and avoid fingertip-on-cube collisions.

L04's joint edit behaves consistently across configurations (arm-y response reduced to just the relative g2c part in descent, hover and early states), hover lift commands rise slightly (safe direction), and descent speed is unchanged, but the early/approach actions change more than for the base (mean |Δa| ≈ 0.11–0.13, max 1.6), as expected when the lateral target moves from a 64 % blend to the full cube position. I need to verify that these changes are the intended lateral correction and not something erratic: in approach/early states the L04 lateral-y velocity command should point toward the cube and scale with g2c_y, while vx and vz commands stay essentially unchanged; I also check which joints carry the large |Δa| and how the recovery (re-open) decisions in the collision episode change at the recorded re-opening moments.

```python
# lateral command vs g2c_y in approach states (train), base vs L04
Ag_b = act_w(Wbase,Oap); Ag_l = act_w(L04,Oap); Vb=vlat(Ag_b); Vl=vlat(Ag_l)
bins = np.digitize(Oap[:,8], [-0.02,-0.01,0.0,0.01,0.02])
print('approach states: g2c_y bin | n | vy base | vy L04 | vx base | vx L04 | vz base | vz L04')
for b in range(6):
    m=bins==b
    if m.sum()<20: continue
    print('  bin %d (g2c_y %+.3f) n=%5d | %+.4f %+.4f | %+.4f %+.4f | %+.4f %+.4f' % (b, Oap[m,8].mean(), m.sum(), Vb[m,1].mean(), Vl[m,1].mean(), Vb[m,0].mean(), Vl[m,0].mean(), Vb[m,2].mean(), Vl[m,2].mean()))
print('corr(vy, g2c_y): base %.2f L04 %.2f' % (np.corrcoef(Vb[:,1],Oap[:,8])[0,1], np.corrcoef(Vl[:,1],Oap[:,8])[0,1]))
da = Ag_l-Ag_b
print('approach mean|da| per joint:', np.round(np.abs(da).mean(0),3), ' frac |da|>0.5 per joint:', np.round((np.abs(da)>0.5).mean(0),3))
# early states (t<20): same breakdown by cube y
Oe_ = otr[:,0:20].reshape(-1,60); Ae_b=act_w(Wbase,Oe_); Ae_l=act_w(L04,Oe_); Veb=vlat(Ae_b); Vel=vlat(Ae_l)
bins = np.digitize(Oe_[:,1], [-0.02,-0.01,0.0,0.01,0.02])
print('early states: cube_y bin | n | vy base | vy L04 | vx base vx L04 | vz base vz L04')
for b in range(6):
    m=bins==b
    if m.sum()<20: continue
    print('  bin %d (cube_y %+.3f) n=%4d | %+.4f %+.4f | %+.4f %+.4f | %+.4f %+.4f' % (b, Oe_[m,1].mean(), m.sum(), Veb[m,1].mean(), Vel[m,1].mean(), Veb[m,0].mean(), Vel[m,0].mean(), Veb[m,2].mean(), Vel[m,2].mean()))
# recovery decisions in target ep 2 at recorded re-open moments
i=2; ts=[t for t in range(80,300) if atg[i,t,7]<-0.5 and atg[i,t-1,7]>=-0.5]
print('ep2 recorded re-open onsets:', ts)
for t in ts:
    seg=otg[i,t-2:t+6]; print('  t=%d a7 recorded %s | base %s | L04 %s' % (t, np.round(atg[i,t-2:t+6,7],2), np.round(act_w(Wbase,seg)[:,7],2), np.round(act_w(L04,seg)[:,7],2)))
```