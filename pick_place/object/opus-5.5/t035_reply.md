HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's grasp descent is a fixed-depth, essentially open-loop motor program, and its close commit is timed mainly by non-height cues (approach progress, joint-2 velocity), so in the target it commits at the training height, on or above the short carton's top.

The unit analysis shows a distributed code. The approach's net vertical command (−3.2 mm/step) is a small residual of many saturated units that each contribute ±3-5 mm/step and flip sign between phases (e.g. units 25, 58 and 130 go from −1 to +1 between approach and lift). No unit is a clean "descent" unit, so a single-unit edit would affect lift and place as well. A quick estimate also shows the commit is about 94% timed: its rise of about 0.08 per step comes mostly from non-height cues, while height adds only about −0.04 per cm. Before choosing between an output-gain fix and a commit or descent-drive fix, I want the shape of the descent program relative to the commit, in both environments. I'll compute hand height above the carton top and horizontal distance to the carton, aligned on the commit step, together with commanded vz. That shows how much extra descent is needed and over what window, and whether the target's commits really happen at the same absolute height as in training (paired by seed).

```python
def aligned_profile(d, eps, top):
    rows=[]
    for e in eps:
        o=d['obs'][e]; a=d['actions'][e]; k=commit_idx(a[:,7])
        if k<45: continue
        for r in range(-40,8,4):
            t=k+r; rows.append((e,r,o[t,51]-(o[5,9]+top), o[t,51], np.linalg.norm(o[t,49:51]-o[t,7:9]), k))
    return np.array(rows)
ptr=aligned_profile(tr, range(100), 0.081); ptg=aligned_profile(tg, range(20), 0.0624)
print(' rel | TRAIN h_above_top  abs_z  dxy | TARGET h_above_top abs_z dxy')
for r in range(-40,8,4):
    m=ptr[:,1]==r; n=ptg[:,1]==r
    print(f'{r:+4d} | {np.median(ptr[m,2]):+.4f} {np.median(ptr[m,3]):.4f} {np.median(ptr[m,4]):.3f} | {np.median(ptg[n,2]):+.4f} {np.median(ptg[n,3]):.4f} {np.median(ptg[n,4]):.3f}')
# paired commit by seed
kk=[(s, commit_idx(tr['actions'][idx_tr[s],:,7]), commit_idx(tg['actions'][i,:,7]), tr['obs'][idx_tr[s],commit_idx(tr['actions'][idx_tr[s],:,7]),51], tg['obs'][i,commit_idx(tg['actions'][i,:,7]),51]) for i,s in enumerate(seeds_tg)]
kk=np.array(kk); print('paired commit step diff (tg-tr) median', np.median(kk[:,2]-kk[:,1]), ' abs z diff median %.4f'%np.median(kk[:,4]-kk[:,3]))
print(np.round(kk,3))
```