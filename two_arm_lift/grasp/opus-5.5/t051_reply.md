HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 49 shows that the recorded variation in grasp timing does not separate early from late grasps well. In training even "late" robot1 grasps succeed 88% of the time, and early grasps are too rare to judge (n = 7 pooled). In the target, robot0's late grasps succeed 44% against 67% for on-time ones, but with only n = 9 each. So the success data cannot set the bias; I will derive it from physics instead.

With a constant close command, I compute how many steps the fitted training and target gripper models need from close onset to finger contact. That gives the extra time Δn the slow gripper needs. Then I measure the slope of the network's a7 pre-activation just before its natural close onset, over all 100 training episodes. The bias that shifts the zero crossing by Δn steps is slope × Δn. I also compute how this changes if the target gripper's rate were 20% slower or faster.

The hypothesis predicts Δn ≈ 5-6 steps and a bias ≈ 0.45-0.55, which agrees with the run 46/48 optimum. A much smaller value would argue for 0.3-0.4.

```python
def steps_to_gap(r, alpha, thr, s0=0.0395, c0=-1.0):
    c=c0; s=s0
    for n in range(1,200):
        c=min(1.0,c+r); s=s+alpha*(0.02*(1-c)-s)
        if 2*s<thr: return n
    return np.nan
for thr in [0.04,0.03,0.025]:
    ntr=steps_to_gap(0.211,0.318,thr); ntg=steps_to_gap(0.111,0.263,thr)
    print(f'gap<{thr}: train gripper {ntr} steps, target gripper {ntg} steps, extra {ntg-ntr}; target rate x0.8: {steps_to_gap(0.111*0.8,0.263,thr)-ntr}, x1.2: {steps_to_gap(0.111*1.2,0.263,thr)-ntr}')
# a7 pre-activation slope before natural onset (train, orig), over windows of k steps
on=base_tr['onset']; pa7=base_tr['pa'][...,7]
for k in [3,5,8]:
    sl=np.array([(pa7[e,on[e]]-pa7[e,on[e]-k])/k for e in range(100) if on[e]>=k]); 
    print(f'slope over last {k} steps before onset: median {np.median(sl):.3f}, p25/p75 {np.percentile(sl,25):.3f}/{np.percentile(sl,75):.3f}')
# robust slope: average pa7 profile aligned at onset
al=np.array([pa7[e,on[e]-12:on[e]+1] for e in range(100) if on[e]>=12]); prof=np.median(al,0)
print('median aligned pa7 profile (t=-12..0):', prof.round(2))
# pre-activation needed: value of median profile at -n steps -> bias that makes crossing n steps earlier
for n in [4,5,6,7]: print(f'lead {n} steps -> bias = -profile[-{n}] = {-prof[12-n]:.2f}')
```