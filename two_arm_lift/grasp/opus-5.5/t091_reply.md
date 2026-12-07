HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. This produces new failures (53, 56, 65, 72, 73, 79, 28). The seed ordering suggests the slow gripper may also prevent some training-environment failures.

Per target episode, the edits shift robot0's closure 2-17 steps earlier. In several original successes (1, 4, 5, 6) best_3 moves closure 11-17 steps before pot rise, and in 6 it lands in the "mid-high" band (−1.0 cm), which is a risk. The failures change less: 53 is still 30 steps late, and 65/73/79 already closed before pot rise in the original yet still failed. That fits the earlier finding that those three fail because the grasp is loaded while the fingers are still closing, not because closure misses the pot rise. More importantly, the seed list suggests the original target success on seeds 0-79 is about 87.5%, equal to training. The training-only failures (20, 30, 33, 36, 42, 57, 78) would then succeed in target. If the slow gripper prevents them, for example by riding out brief open commands during the hold, then a fix that leaves the hold untouched keeps that benefit. If instead their target success is chaotic, a fix that makes behaviour more train-like could bring those failures back. I will classify how each training failure fails: never lifted, dropped late, and whether robot0's or robot1's gripper opened during the hold. I will compare this with the hold-phase gripper behaviour of the target failures.

```python
names_ph = list(dtr['phase_names'])
def fail_profile(o, a, ph, succ):
    g0=o[:,65]-o[:,66]; g1=o[:,115]-o[:,116]; sc=ph[:,5]; 
    t_s = np.where(sc)[0]; first_s = t_s[0] if len(t_s) else -1; last_s = t_s[-1] if len(t_s) else -1
    # gripper open events after first success: steps with a7<0 / a15<0, and max gap increase
    after = slice(first_s if first_s>=0 else 100, 500)
    neg7 = (a[after,7]<0).sum(); neg15=(a[after,15]<0).sum()
    lost = last_s+1 if (last_s>=0 and last_s<499) else -1
    w = slice(max(lost-15,0), lost+1) if lost>0 else slice(0,0)
    return dict(first_s=first_s, lost=lost, neg7=int(neg7), neg15=int(neg15),
                g0_at_loss=(g0[w].min().round(3), g0[w].max().round(3)) if lost>0 else None,
                g1_at_loss=(g1[w].min().round(3), g1[w].max().round(3)) if lost>0 else None,
                a7_min_loss=a[w,7].min().round(2) if lost>0 else None, a15_min_loss=a[w,15].min().round(2) if lost>0 else None,
                final_z=(o[-1,2]-o[0,2]).round(3), grasp_onsets0=int(np.sum(np.diff(ph[:,2].astype(int))==1)), grasp_onsets1=int(np.sum(np.diff(ph[:,3].astype(int))==1)))
print('TRAIN failures:')
for s in [11,14,20,30,33,36,42,57,68,78]+[80+i for i in range(20) if not Str[80+i]]:
    print(s, fail_profile(Otr_[s], dtr['actions'][s], Ptr[s], Str[s]))
print('TARGET failures:')
for e in range(10,20):
    print(seeds_t[e], fail_profile(Ot[e], dtg['actions'][e], Ptg[e], succ_t[e]))
print('hold-phase a7<0 steps: train succ eps median', np.median([fail_profile(Otr_[s], dtr['actions'][s], Ptr[s], 1)['neg7'] for s in range(100) if Str[s]]),
      ' target succ eps median', np.median([fail_profile(Ot[e], dtg['actions'][e], Ptg[e], 1)['neg7'] for e in range(10)]))
```