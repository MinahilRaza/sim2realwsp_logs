HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

I now have the run 80 evaluator. surrogate_hd runs the batched surrogate2 over the 100 training initial states (t0 = 5, 190 steps) in target geometry (carton centre −1.85 cm, top TOP_TG) or training geometry. build_F2 is the weight-space form of the remap_meandir observation transform. This run checks the constants (DZH, DZM, EZG, DQ, TOP_*) and whether build_F2(W_orig) equals the run-19 WE. It then confirms that the weight edit, with no observation transform, reproduces run 80's "(i) mean-direction" result (target good 0.94, above 0.04).

I also run surr_grid for base and F2 over carton half-heights 5.0-8.1 cm. That shows whether the fix holds if the carton height differs from my estimate, which is the robustness question. If the weight edit matches the transform and stays good over a range of heights around 6.2 cm, it is a robust, physically grounded candidate.

```python
print('DZH',DZH,'DZM',DZM,'EZG',np.round(EZG,4),'DQ',np.round(DQ,4),'TOP_TG',TOP_TG,'TOP_TR',TOP_TR, 'Oo',Oo.shape)
W_F2b = build_F2(W_orig)
print('build_F2 vs WE: b0', float(np.abs(W_F2b['b0']-WE['b0']).max()), 'W0', float(np.abs(W_F2b['W0']-WE['W0']).max()))
# clipping check: fraction of normalised inputs that cross clip after shift
x0 = normalize(Oall); 
xs_ = normalize(remap_meandir(Oall))
print('clip_obs', NORM['clip_obs'], 'frac |x|>=clip orig', float((np.abs(x0)>=NORM['clip_obs']-1e-6).mean()), 'remapped', float((np.abs(xs_)>=NORM['clip_obs']-1e-6).mean()))
t1=time.time()
for lab, Wc in [('BASE', W_orig), ('F2 weights', W_F2b)]:
    for geom in ['target','train']:
        print(f"{lab:12s} {geom:6s}", surrogate_hd(Wc, None, geom))
print('half-height grid (good/above/never/step) halves 5.0,5.6,6.2,7.0,8.1 cm')
print('BASE', surr_grid(W_orig)); print('F2  ', surr_grid(W_F2b))
print('time', round(time.time()-t1,1))
```