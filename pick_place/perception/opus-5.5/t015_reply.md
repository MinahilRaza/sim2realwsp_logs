HYPOTHESIS: The target corrupts the carton-position sensor with a constant world-frame bias b ≈ (+0.015, +0.015, 0) m plus white noise (≈ 3 mm). The policy is hurt mainly through milk_to_eef_pos, which carries the gripper-frame error R^T·b.

In the gripper frame, the m2e error over pre-grasp training states is (0.005, −0.018, 0.004) m on average. The y and z components vary little (std 2.4 mm), and x varies more (std 9 mm) because the gripper yaw changes. eef_quat never flips sign and always has x > 0. That means a first-order Taylor expansion of R(q)^T·b in eef_quat is well-posed and can absorb most of the orientation dependence. Before building the edits I want a precise bias estimate. I will take target milk_pos minus training milk_pos on matched seeds, over steps where the carton is untouched in both runs. Seeds share initial states, so the training value is the true position. The result should be a stable mean with a small standard error and an x/y estimate near 0.015 m. A clearly different value, or one that varies between episodes, would change the size of the correction.

```python
diffs=[]; per_ep=[]
for e in range(20):
    s=seeds[e]
    g_tr = tr['phase_first_step'][s,1]; g_tg = tg['phase_first_step'][e,1]
    g_tr = 500 if g_tr<0 else g_tr; g_tg = 500 if g_tg<0 else g_tg
    # carton static in train: milk_pos constant; require train milk unchanged from step 0
    mt = tr['obs'][s,:,7:10]
    static = np.all(np.abs(mt - mt[5]) < 2e-4, axis=1)
    t = np.arange(1, min(g_tr, g_tg))
    t = t[static[t]]
    d = tgo[e,t,7:10]-mt[t]
    diffs.append(d); per_ep.append([s, len(t), *d.mean(0).round(4)])
D=np.concatenate(diffs)
print(pd.DataFrame(per_ep, columns=['seed','n','bx','by','bz']).to_string())
print('pooled bias', D.mean(0).round(5), 'SE', (D.std(0)/np.sqrt(len(D))).round(5), 'noise std', D.std(0).round(5), 'n', len(D))
from scipy import stats
print('per-axis normality (skew, kurt):', stats.skew(D-D.mean(0)).round(3), stats.kurtosis(D-D.mean(0)).round(3))
```