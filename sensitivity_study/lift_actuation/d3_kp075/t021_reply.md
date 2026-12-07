HYPOTHESIS: The 3-step delay (with kp 37.5) makes the loop on the lateral joints (0,2,4,6) oscillate slowly, which makes the gripper close early and off-centre and re-open by long a7<0 runs (≥7 steps). Scaling down only the lateral rows of W2 removes the excess loop gain without changing the in-plane approach.

The y-relaxation regression fails its own check: R² is 0.00–0.12 in train and 0.01–0.03 in target, so k and the "predicted |y| at close" numbers derived from it (0.0132 mean at g=0.25) are not usable. What the data do show is that train |y| at first close is 0.0062 on average when the first grasp lifts (0.0121 in the 4 cases that do not, n=4), and in target |y| does not separate lifted from unlifted first grasps (0.0151 vs 0.0136) while |x| does (0.0260 for the 6 lifted, 0.0459 for the 14 unlifted). So the x offset at first close is the discriminator for first grasps in target. Removing wobble on the recorded observations moved the mean |x| from 0.0399 to 0.0262, which is close to the lifted group but still about 2.6 cm. I cannot tell from this how much the lateral ×0.25 slows y alignment; I will state this as an open risk. For the choice of g_lat I use the margin rule that the saved value must meet on the measured plant (near and grasped rho90 ≤1.005 at delay 3, kp 37.5, and ≤1.03 at delay 4): run 15 gives 1.000/1.002 at delay 3 and 1.018/1.016 at delay 4 for 0.25, whereas 0.3 already gives 1.008 (grasped) at delay 3, so I keep 0.25. I now re-save W2/b2 with only the lateral rows scaled (in-plane rows restored to the original), verify from disk again, and write the corrected notes.

```python
W2o=np.asarray(load_original('W2')).copy(); b2o=np.asarray(load_original('b2')).copy()
g=np.ones(8); g[LAT]=0.25
save_edit('W2',(W2o*g[:,None]).astype(W2o.dtype)); save_edit('b2',(b2o*g).astype(b2o.dtype))
print('edited:',edited())
Wc=current_weights()
for k_ in ['W0','b0','W1','b1']: print(k_,'unchanged',np.array_equal(np.asarray(Wc[k_]),np.asarray(W[k_])))
ratio=[float(np.median(np.asarray(Wc['W2'])[i]/W2o[i])) for i in range(8)]; print('row ratios W2',ratio,' b2 ratios',(np.asarray(Wc['b2'])/b2o).round(3))
for nm,o in [('train all',OTa.reshape(-1,60)),('target',OGa.reshape(-1,60))]:
    oc=np.asarray(policy_forward(Wc,o)[-1],float); oo_=np.asarray(policy_forward(W,o)[-1],float)
    print(nm,'in-plane pre-clip max diff %.1e , a7 max diff %.1e , lateral ratio check %.4f'%(np.abs(oc[:,INP]-oo_[:,INP]).max(),np.abs(oc[:,7]-oo_[:,7]).max(),float(np.median(oc[:,LAT][np.abs(oo_[:,LAT])>0.05]/oo_[:,LAT][np.abs(oo_[:,LAT])>0.05]))))
import shutil; shutil.copytree('/work/edited','/work/best_2',dirs_exist_ok=True)
open('/work/notes.md','a').write('''
## REVISION (current best, /work/edited = /work/best_2): lateral rows only
W2,b2 rows 0,2,4,6 x0.25; all other rows original (in-plane x0.8 REMOVED: it changed the commanded vx/vz slope at train reach states by -20..-50% and sped the descent, refuting the "<=10%" guess).
Corrections: (1) gripper integrator threshold is >=7 open steps (5 never opens, 6 in 21%); 13/18 target drops preceded by such run, 15/18 with >=5; a7 runs >=7: raw 11, lateral-smoothed 6, in-plane-smoothed 4, all-smoothed 4 (small n, the earlier 44->13 vs 35 used >=5 threshold).
(2) scored settings: 14 distinct (g_lat,g_inp) pairs + lead + derivative-scale variants, about 30 in total, chosen by me, not by an automatic search.
(3) regression of v_y on g2c_y is useless (R2<0.12), y-slowdown from x0.25 is NOT estimated (open risk); first-grasp lift in target is separated by |x| (0.026 lifted vs 0.046 unlifted, n=6/14) not |y|.
(4) acc-input scaling rejected, in-plane lead at full gain rejected, vel-input scaling (44->20 on recorded obs) not used (changes all outputs, not tested in the loop by itself).
''')
```