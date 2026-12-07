HYPOTHESIS: The target gripper's command ramp is about 2.6-3.1x slower in both directions. In the original policy the slow finger closing reads as nearly stopped, so the arm's lift latch fires before the fingers reach the carton. The 20-step opening dead time adds drops after disturbed carries. Separately, some target episodes stall with the fingers part-way closed.

The notes are updated with all findings and the comparison: A is kept, while B (latch-pathway amplification) and C (a7 bias) are rejected. One failure mode is still unexplained at the mechanism level: the stalls in seeds 3, 10, 14 and 21, where the fingers stop at 6.0-7.5 cm. Run 64 showed only 12% negative a7 in target closing windows, so a simple net-duty explanation does not fit.

I will trace seed 10 and seed 14 in the target over the stall. The trace covers finger width and velocity, recorded a7, a7 under Fix A, eef height and carton height. It tells me whether the stall comes from a7 blips, from the fingers being blocked by the carton (rotated, hitting corners), or from the carton tipping. If the fingers are blocked or the carton tips, the stall is a contact outcome of pressing during the long closure, not a sensor problem. If a7 commits negative while the fingers are still free, there may be a further reading error.

```python
for s in [10,14]:
    e=int(np.where(seeds_tg==s)[0][0]); o=TGO[e]; a=TGA[e]
    w=o[:,60]-o[:,61]; v=o[:,62]-o[:,63]
    aA=acts(Wc,o)[:,7]
    st=np.where((v<-0.01)&(w>0.06))[0][0]
    print('seed',s,'milk quat z-rot proxy',np.round(o[0,10:14],3))
    print(' (t, w, v, a7_rec, a7_A, eefz, milkz, milk_xy)')
    for t in range(st-2, st+44, 2):
        print('  ',t, round(float(w[t]),4), round(float(v[t]),4), round(float(a[t,7]),2), round(float(aA[t]),2), round(float(o[t,51]),3), round(float(o[t,9]),3), np.round(o[t,7:9],3).tolist())
    print('  train same seed: grasp first',tr['phase_first_step'][s], 'success',bool(tr['success'][s]))
```