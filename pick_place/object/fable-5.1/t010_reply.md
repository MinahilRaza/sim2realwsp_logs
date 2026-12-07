HYPOTHESIS: The target carton is ~3.7 cm shorter (centre z 0.862 vs 0.881); the policy's descent depth and closing time are tied to the absolute hand/joint configuration and respond weakly (and in the wrong direction) to the carton-height inputs, so the hand stops ~1.5-2 cm too high relative to the shorter carton and closes on its top edge or on air.

Surprisingly, shifting the carton-height inputs to target-like values makes the mean commanded vertical motion slightly upward (+1.2 mm/step, median +0.1) and delays closing (a7 −0.12), while shifting eef z alone does nothing (the net uses joint angles, not eef z, for height). So the network has no learned "descend further when the carton is lower" response; if anything it backs off. To see this at the decision point I will look at the fine time series (steps 85-120) of hand height, commanded dz, and gripper command for seed 1 in both environments, and restrict the counterfactual to final-descent samples (hand within 3 cm horizontally, fingers open), checking the distribution of the response rather than the mean.

```python
s = 1; i = list(seeds).index(s)
for label, D, e in [('TRAIN', TR, s), ('TARGET', TG, i)]:
    o = D['obs'][e]; a = D['actions'][e]
    dz = cmd_disp(o[85:121], a[85:121])[:,2]
    print(label, 'seed 1')
    print('  t     :', ' '.join(f'{t:6d}' for t in range(85,121,2)))
    print('  eef z :', ' '.join(f'{v:6.3f}' for v in o[85:121:2,51]))
    print('  rel z :', ' '.join(f'{v:6.3f}' for v in o[85:121:2,2]))
    print('  cmd dz:', ' '.join(f'{v*1000:6.1f}' for v in dz[::2]))
    print('  a7    :', ' '.join(f'{v:6.2f}' for v in a[85:121:2,7]))
    print('  finger:', ' '.join(f'{v:6.3f}' for v in o[85:121:2,60]))
# final-descent samples
mask = (np.linalg.norm(O[:,49:51]-O[:,7:9],axis=1) < 0.03) & (O[:,60] > 0.035)
print('n final-descent samples', mask.sum())
Of = O[mask]; d0f, a0f = disp_for(Of)
for k in ['both (target-like)', 'both -5cm', 'eef z +1.85cm']:
    d, a = disp_for(variants[k][mask])
    dd = 1000*(d[:,2]-d0f[:,2])
    print(f'{k:20s}: delta dz percentiles 10/25/50/75/90: {np.percentile(dd,[10,25,50,75,90])}, delta a7 pct: {np.percentile(a[:,7]-a0f[:,7],[10,50,90])}')
print('baseline final-descent cmd dz pct', np.percentile(1000*d0f[:,2],[10,25,50,75,90]), 'a7 pct', np.percentile(a0f[:,7],[10,50,90]))
```