HYPOTHESIS: The target environment corrupts only the pot-position measurement (constant +0.0098 m world-x bias plus iid ≈3 mm per-axis noise in pot_pos, handle0/1_xpos, gripper0/1_to_handle); the 1 cm aiming error displaces the grasp points, so robot0 either gets physically blocked above handle0 (seeds 7, 37, 43), closes on nothing (seed 5), or takes a marginal grasp that slips during the lift (seed 12), while the noise by itself is nearly harmless.

Run 10 showed that in the stuck states robot0 is physically blocked, not waiting: it steadily commands joint 1 at about +0.65 (a commanded grip-site motion of roughly −15 mm in y and −20 mm in z per step) yet the grip site drifts only a few mm over 100-200 steps and stays 2.8 cm above handle0. Seeds 5 and 12 show the other consequences of the displaced aim: in seed 5 robot0 closes its fingers completely on nothing (finger gap 0.002 m), and in seed 12 it grasps 6 mm higher and 6 mm sideways compared with training and loses the handle at step ~150 during the lift. Because the target set was built from the first 10 successes and first 10 failures in seed order (seeds 0-13 complete, then only failures up to 43), I can estimate the real target success rate and compare it with training on the same seeds; that gives the size of the loss the fix has to recover. I will also test whether noise does harm on its own by comparing hold-phase behaviour (gripper contact onsets, action roughness, pot height stability) between successful target episodes and their matched training episodes; similar numbers would support the view that removing the bias is sufficient.

```python
# Selection logic and implied target success rate
print('target seeds with labels:', [(int(s), int(v)) for s, v in zip(tg_seed, tg['success'])])
tr_fail_seeds = tr_seed[~tr['success'].astype(bool)]
print('train failure seeds:', tr_fail_seeds.tolist())
sub = tr_seed <= 43
print('train success on seeds 0..43: %d / %d' % (tr['success'][sub].sum(), sub.sum()))
print('target failures among seeds 0..43 (if first-10 failures were selected): 10 / 44 -> success %.1f%%' % (100 * 34 / 44))
print('train failures with seed<=43 that are NOT in the target list (=> target successes):', [int(s) for s in tr_fail_seeds if s <= 43 and s not in tg_seed])
print('target failures that are train successes:', [int(s) for s, v in zip(tg_seed, tg['success']) if not v and tr['success'][np.where(tr_seed == s)[0][0]]])

# train failure modes
pfs = tr['phase_first_step']
for j in np.where(~tr['success'].astype(bool))[0]:
    ph = tr['phases'][j]
    print(f'  train seed {tr_seed[j]:3d}: ret {tr["episode_return"][j]:6.1f} first {dict(zip(phase_names, pfs[j].tolist()))}  grasp0 share {ph[:,2].mean():.2f} grasp1 share {ph[:,3].mean():.2f} success share {ph[:,5].mean():.2f} final pot z {obs_tr[j,-1,2]:.3f}')

# Hold-phase comparison: successful target episodes vs matched train (steps 150-499)
def onsets(b): return int((b[1:] & ~b[:-1]).sum())
rows = []
for e in np.where(succ_tg)[0]:
    j = jm[e]
    r = dict(seed=int(tg_seed[e]))
    for name, obs, act, ph, k in (('tr', obs_tr, act_tr, tr['phases'], j), ('tg', obs_tg, act_tg, tg['phases'], e)):
        a = act[k, 150:].astype(np.float64)
        r[name + '_on0'] = onsets(ph[k, :, 2]); r[name + '_on1'] = onsets(ph[k, :, 3])
        r[name + '_g0sh'] = ph[k, 150:, 2].mean(); r[name + '_g1sh'] = ph[k, 150:, 3].mean()
        r[name + '_rough'] = np.abs(np.diff(a, axis=0)).mean()
        z = obs[k, 150:, 2].astype(np.float64)
        r[name + '_zmean'] = z.mean()
        r[name + '_grip0'] = a[:, 7].mean(); r[name + '_grip1'] = a[:, 15].mean()
        r[name + '_ret'] = float((tr if name == 'tr' else tg)['episode_return'][k])
    rows.append(r)
dfh = pd.DataFrame(rows)
print(dfh.round(3).to_string(index=False))
print('means:\n', dfh.mean().round(3).to_string())
```