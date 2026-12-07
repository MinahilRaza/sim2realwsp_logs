HYPOTHESIS: The target carton is about 3.7 cm shorter, with its top near 0.925 m. The policy grasps with a learned "dip and close" whose depth is set by the arm's absolute height (joint inputs), so in the target its dip bottom (≈0.936 m) is at or above the carton top and the fingers close on air or on the thin gable.

The joint direction for "hand up, orientation fixed" is stable within the grasp configurations: per cm, about -0.028 rad on joint 2 and -0.014 rad on joints 4 and 6, with spread ≤0.004 rad. It drifts somewhat by the carry and place configurations (joints 1, 3, 5 and 7 pick up ±0.01). A constant joint offset in the input can be implemented exactly in the network. q+δ is a bias change, and (cos q, sin q) → (cos(q+δ), sin(q+δ)) is a fixed 2×2 rotation of each normalised cos/sin column pair, so W0/b0 can represent it exactly. Before building it, I want to understand how the original policy recovers in the target successes, where grasps eventually happen at about 0.896 m. If the policy has a closed-loop retry that re-opens and descends lower, the virtual-height fix should simply make the first attempt land where the retries do. I'll trace target seed 0 (failed close at step 76, grasp at step 121) and seed 8 (grasp at step 73) through the approach.

```python
def trace(d, e, t0, t1, step=2):
    o=d['obs'][e]; a=d['actions'][e]; cd=cmd_disp(o[t0:t1],a[t0:t1])
    for k,t in enumerate(range(t0,t1)):
        if (t-t0)%step: continue
        print(t, 'eefz %.4f'%o[t,51], 'dzc %.4f'%(o[t,51]-o[t,9]), 'dxy %.3f'%np.linalg.norm(o[t,49:51]-o[t,7:9]), 'vz_cmd %+6.2f'%(1000*cd[k,2]), 'grip %+.2f'%a[t,7], 'q %.4f'%(o[t,60]-o[t,61]), 'tilt %.0f'%tilt(o[t,10:14]), 'ph', d['phases'][e,t].astype(int)[:3])
print('TARGET seed 0'); trace(tg, 0, 66, 130, 3)
```