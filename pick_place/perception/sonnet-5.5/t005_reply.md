HYPOTHESIS: The target environment adds a constant world-frame bias of about (+1.5, +1.5, ~0) cm plus white noise (about 3 mm std per axis) to the carton position observation. Both milk_pos and milk_to_eef_pos are affected (the latter rotated into the gripper frame). The true carton is where it was in training, so the policy aims its reach and grasp about 2.1 cm off the carton.

The residual of target milk_pos relative to the true resting position is the same in every episode: mean (+0.0149, +0.0150, -0.0042) m, with per-episode spread of only 0.5 mm. On top of that sits white noise (lag-1 autocorrelation about 0) with std about 3 mm. milk_to_eef_pos carries the same perturbation at the same step (correlation 0.95 in x and z), so the two fields are consistent with each other and would mislead the policy coherently. The z component is probably an artifact: the training carton settles a few mm after step 0. I'll recheck z against the training carton's settled height. Then I'll test the "true carton is elsewhere" alternative using the ground-truth reach flag (true distance < 5 cm). If the flag matches distances computed from the de-biased position far better than from the raw observation, the bias is an observation error, not a moved carton.

```python
print('train milk z step0 vs step 20-40 mean:', o_tr[:5,0,9], o_tr[:5,20:40,9].mean(1))
true_rest = o_tr[:,20:40,F['milk_pos']].mean(1)  # true resting pos (train, before contact? check first contact)
print('train first grasp steps', tr['phase_first_step'][idx][:,1])
res2 = np.array([o_tg[e,:40,F['milk_pos']] - true_rest[e] for e in range(20)])
bias = res2.reshape(-1,3).mean(0); print('bias vs settled pos', bias, 'noise std', res2.reshape(-1,3).std(0))
# reach-flag test: in target, steps before first grasp onset where the carton hasn't moved
ph_tg = tg['phases']
agree_obs=[]; agree_deb=[]; agree_true=[]
for e in range(20):
    fg = tg['phase_first_step'][e,1]; T = fg if fg>0 else 500
    # carton unmoved? use steps where de-biased pos close to rest
    eef = o_tg[e,1:T+1,F['eef_pos']]  # eef after step t is obs at t+1
    milk_obs = o_tg[e,1:T+1,F['milk_pos']]
    flag = ph_tg[e,:T,0]
    d_obs = np.linalg.norm(milk_obs-eef,axis=1); d_deb = np.linalg.norm(milk_obs-bias-eef,axis=1)
    d_true = np.linalg.norm(true_rest[e]-eef,axis=1)
    agree_obs.append(((d_obs<0.05)==flag).mean()); agree_deb.append(((d_deb<0.05)==flag).mean()); agree_true.append(((d_true<0.05)==flag).mean())
print('reach flag agreement obs', np.mean(agree_obs).round(4), 'debiased', np.mean(agree_deb).round(4), 'true rest', np.mean(agree_true).round(4))
```