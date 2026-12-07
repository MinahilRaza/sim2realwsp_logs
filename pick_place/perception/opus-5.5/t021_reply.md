HYPOTHESIS: The target corrupts the carton-position sensor with a constant world-frame bias b = (0.015, 0.015, 0) m plus about 3 mm white noise. The policy follows the perceived carton position, so it misplaces the hand by 1–2 cm (mainly through the m2e input) and grasps late or not at all. An orientation-aware first-layer correction (Fix B) removes almost all of this.

Fix B holds up under every stress test. On target orientations the Taylor error is RMS ≤ 1.7 mm (max 7.7 mm), against 9.2 mm for the constant correction. In the ±15-step grasp window, the bias-induced action error falls from 0.093/0.059 (arm/gripper) to 0.003/0.002. With noise it is 0.020/0.016, which equals the noise-only floor of the original policy. Gripper-sign agreement is 99.8% (none: 97.0%, Fix A: 99.0%). Using the home orientation as reference still leaves only 0.011/0.013, and misjudging the bias size by ±20% leaves about 0.02. Fix A is consistently 5–7× worse. I will now save Fix B (W0 and b0) and copy it to /work/best_1. The offline check for this save: on the raw target observations, the edited network should match the original network fed bias-corrected target observations (milk_pos − b, m2e − R_t^T·b), with max error explained by the Taylor residual. On the static pre-grasp target steps, it should also match the original network on noise-free true observations, up to the noise floor.

```python
import shutil
W0B, b0B = make_edit('B')
save_edit('W0', W0B.astype(np.float32)); save_edit('b0', b0B.astype(np.float32))
WB = current_weights()
print('edited:', edited())
# offline check on target obs
tg_flat = tgo.reshape(-1,64).copy()
clean_tg = tg_flat.copy()
clean_tg[:,7:10] -= b_true
clean_tg[:,0:3] -= Rot.from_quat(tg_flat[:,52:56]).inv().apply(np.broadcast_to(b_true,(len(tg_flat),3)))
A_fix_tg = policy_act(WB, tg_flat); A_orig_cleaned = policy_act(Wbase, clean_tg.astype(np.float32)); A_orig_tg = policy_act(Wbase, tg_flat)
print('target: |fixB(raw) - orig(bias-removed)| mean arm/grip', np.abs(A_fix_tg-A_orig_cleaned)[:,:7].mean().round(4), np.abs(A_fix_tg-A_orig_cleaned)[:,7].mean().round(4), 'max', np.abs(A_fix_tg-A_orig_cleaned).max().round(3))
print('target: |orig(raw) - orig(bias-removed)| mean arm/grip', np.abs(A_orig_tg-A_orig_cleaned)[:,:7].mean().round(4), np.abs(A_orig_tg-A_orig_cleaned)[:,7].mean().round(4))
# static pre-grasp target steps vs noise-free truth (use train milk pos for the matched seed)
devs_fix=[]; devs_orig=[]
for e in range(20):
    s=seeds[e]; g=tg['phase_first_step'][e,1]; g = 500 if g<0 else g
    mt = tr['obs'][s,:,7:10]
    t = np.arange(1, min(g, 120))
    t = t[np.all(np.abs(mt[t]-mt[5])<2e-4,axis=1)]
    o = tgo[e,t].copy(); oc = o.copy()
    oc[:,7:10] = mt[t]
    oc[:,0:3] = Rot.from_quat(o[:,52:56]).inv().apply(mt[t]-o[:,49:52])
    a_truth = policy_act(Wbase, oc)
    devs_fix.append(np.abs(policy_act(WB,o)-a_truth)); devs_orig.append(np.abs(policy_act(Wbase,o)-a_truth))
df_=np.concatenate(devs_fix); do_=np.concatenate(devs_orig)
print('static target steps n',len(df_),': fixB vs truth arm/grip', df_[:,:7].mean().round(4), df_[:,7].mean().round(4), '| orig vs truth', do_[:,:7].mean().round(4), do_[:,7].mean().round(4))
os.makedirs('/work/best_1', exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f), '/work/best_1/')
print(os.listdir('/work/best_1'))
```