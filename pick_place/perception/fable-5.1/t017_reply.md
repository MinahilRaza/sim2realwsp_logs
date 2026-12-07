HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation; the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so the hand descends ~2 cm off the true carton, knocks or pushes it, and the grasp fails or comes too late.

Fix A is saved and verified (mean |ΔA| 0.0054 vs 0.066 unedited, relative to the ideal de-biased behaviour). Now I check the robustness of the quaternion-linear correction: where in the episode its residual error is largest (I suspect the first ~20 steps, when the hand is still in the home orientation and far from the carton, where a cm-level error is harmless), whether the quaternion sign convention is consistent in both datasets (a q↔−q flip would break a linear correction), and how the residual error distributes across all 100 training initial states. If the large residuals are confined to early far-away steps and signs are consistent, the fix should generalise to unseen initial states.

```python
ap_tr = f0 + (O[...,52:56]-q0)@J.T
err_tr = np.linalg.norm(G_tr-ap_tr, axis=-1)   # (100,500) metres
print('residual |err| by time window (mean, 95%, max) over 100 train eps:')
for a_,b_ in [(0,5),(5,20),(20,40),(40,80),(80,150),(150,500)]:
    e=err_tr[:,a_:b_]; print(f'  steps {a_:3d}-{b_:3d}: mean {e.mean()*1000:.1f} mm, 95% {np.quantile(e,0.95)*1000:.1f} mm, max {e.max()*1000:.1f} mm')
# distance hand-carton when error > 8 mm
dist = np.linalg.norm(O[...,7:10]-O[...,49:52],axis=-1)
big = err_tr>0.008
print('steps with residual >8mm: ', big.sum(), 'of', big.size, '; hand-carton distance at those steps: median', np.median(dist[big]), 'min', dist[big].min())
# residual during the 10 steps before grasp onset per episode
pre10=[]
for s in range(100):
    g=tr['phase_first_step'][s,1]
    if g>10: pre10.append(err_tr[s,g-10:g].mean())
print('residual in 10 steps before grasp: mean', np.mean(pre10)*1000, 'mm, max', np.max(pre10)*1000, 'mm')
# quaternion sign consistency
print('train frac eef_quat x<0:', (O[...,52]<0).mean(), ' min x', O[...,52].min(), '| target frac x<0:', (Otg[...,52]<0).mean(), ' min x', Otg[...,52].min())
print('eef_quat_site x sign train/target min', O[...,56].min(), Otg[...,56].min())
```