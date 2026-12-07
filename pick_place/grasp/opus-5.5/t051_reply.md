HYPOTHESIS: The target gripper ramps about 3x slower in both directions. Slowly closing fingers read as stalled, so the policy lifts before the grasp is made. That is the main failure: 8 of 10 target failures had no two-pad grasp. The slower opening (about 20 steps of dead time) matters only after an already disturbed lift.

Run 49 shows the release delay is a minor risk on its own. The ten target successes end with the carton at x -0.068 to 0.008 and y 0.148 to 0.232. That is close to the training final distribution (x mean -0.007, sd 0.032; y mean 0.169) and inside the compartment. In training, release onset lags carry onset by more than 8 steps in only 2.7% of episodes. The two target drops (seeds 4 and 17) followed disturbed lifts that started 22-24 steps late. So I will not add a release-specific edit and will keep the focus on the grasp mechanism.

Next is the second grasp failure type, seed 3: a7 dithers while the fingers stall part-way. I will trace a7, finger width and finger velocity over the closing window, comparing original and Fix A outputs on the recorded states. If Fix A keeps a7 positive once closing starts, it also covers this failure. If a7 still flips sign at a stalled width, there is a separate pathway (e.g. a width-based "re-open" response) that the sensor recalibration does not address.

```python
for s in [3, 9, 21]:
    e=int(np.where(seeds_tg==s)[0][0]); o=tg['obs'][e]; a=tg['actions'][e]
    w=o[:,60]-o[:,61]; v=o[:,62]-o[:,63]
    st=np.where(a[:,7]>0)[0]; t0=max(st[0]-3,0) if len(st) else 50
    aO=acts(Wo,o); aA=acts(Wc,o)
    q=o[:,14:21].astype(np.float64); Jb=jac_batch(q)
    dzO=np.einsum('nij,nj->ni',Jb,0.05*np.clip(aO[:,:7],-1,1))[:,2]*1000
    dzA=np.einsum('nij,nj->ni',Jb,0.05*np.clip(aA[:,:7],-1,1))[:,2]*1000
    print('seed',s,'(t, width, wvel, eefz, milkz, a7_orig, a7_A, dz_orig, dz_A)')
    for t in range(t0, min(t0+60,500), 2):
        print('  ',t, round(float(w[t]),4), round(float(v[t]),4), round(float(o[t,51]),3), round(float(o[t,9]),3), round(float(aO[t,7]),2), round(float(aA[t,7]),2), round(float(dzO[t]),1), round(float(dzA[t]),1))
```