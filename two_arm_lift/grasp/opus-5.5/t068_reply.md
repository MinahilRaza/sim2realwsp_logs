HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 66 confirms F1g at amplitude 0.55 is saved and backed up in /work/best_2 (W2[7,202] and W2[7,31] each -0.147, b2[7] +0.287). No action other than a7 changes on any recorded state. The offline proxies are 93-95% closed by lift start, 3% late contacts, 19% early contacts, and a median lag of 1.5 steps against the training twin (the original policy lagged 7).

Most env-caused failures now close 2-4 steps before their lift start: seed 65 at step 48 vs lift at 51, 72 at 33 vs 37, 73 at 43 vs 47. Seeds 79 and 56 are still borderline: 47 vs 48 and 37 vs 36.

The main remaining risk is the hover episodes. Target successes seeds 1 and 6 would now close about 30-40 steps earlier, at steps 32 and 30. I will check where the grip site is relative to the handle at those predicted contacts, compared with the recorded grasps. I will also check whether misses are recoverable in the target, that is, whether some recorded target successes needed a full close on nothing followed by a retry.

If hover contacts are within about 1 cm of the reference grasp pose, or if retries recover in the target, the hover risk is acceptable. Otherwise I need to rethink the gate.

```python
tc25_b=first_below(sim_gripper(Wbest,obs_tg,0.111,0.263)[0],0.025,5)
print('target seed | edit contact step | dz dh at edit contact | recorded grasp0 step, dz dh there | robot1 grasped by edit contact?')
for i,s in enumerate(seeds_tg):
    t=tc25_b[i]; tg0=g0_tg[i]
    a=obs_tg[i,t,13:16] if t>=0 else np.full(3,np.nan); b=obs_tg[i,tg0,13:16] if tg0>=0 else np.full(3,np.nan)
    print(f'{s:3d} succ {tg["success"][i]:d} | {t:4d} | {a[2]:+.3f} {np.linalg.norm(a[:2]):.3f} | {tg0:4d} {b[2]:+.3f} {np.linalg.norm(b[:2]):.3f} | {bool(ph_tg[i,:t+1,3].any()) if t>=0 else None}')
# retries in target / train successes: full close on nothing (gap<0.01 without grasp0) before the first success step
for nm,o,ph,succ,pfs in [('train',obs_tr,ph_tr,tr['success'],tr['phase_first_step']),('target',obs_tg,ph_tg,tg['success'],tg['phase_first_step'])]:
    n_retry=0; n_retry_succ=0
    for e in range(o.shape[0]):
        ts=pfs[e,5] if pfs[e,5]>=0 else 500
        cn=(gap(o[e,:ts])<0.01)&(~ph[e,:ts,2])
        if cn.any(): n_retry+=1; n_retry_succ+=int(succ[e])
    print(f'{nm}: episodes with a full close on nothing before first success: {n_retry}, of which final success {n_retry_succ}')
```