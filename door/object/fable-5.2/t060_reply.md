HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The finger analysis sharpens the picture. In all 94 successful training episodes the door-side finger passes around the lever tip with only 1-16 mm to spare (median 6 mm) and then sits behind the lever with 15-41 mm of overlap (median 34 mm), finger centre about 21 mm behind the lever's centre plane. In the target no episode gets the finger behind the lever at all (overlap -0.5 to -21 mm, finger 2-18 mm in front of or inside where the long lever would be), so even the two target successes were lucky presses on the tip. This means both margins are tight and only a shift equal to the lever shortening reproduces the trained manoeuvre; a nominal 45 mm (kappa = 1) is the right choice, not a compromise value. I will now run the per-episode robustness prediction for V4: map every recorded training trajectory to the true states the edited policy would produce (the self-consistent mapping), then recompute the crossing clearance and hook overlap against a short lever with the tip at -18, -20 and -22 mm, for all 94 initial conditions. I also verify the exact identity between the edited network and the original network on the virtual observations, and check that observation clipping is not triggered. Success criterion: crossing clearance and overlap distributions close to the training ones for all three tip positions.

```python
W_V4 = build_from(G_V4, L4, c4)
O_trn_all = obs_trn.reshape(-1, 64).astype(np.float64)
# (a) identity: edited(obs) == orig(obs + G(L obs + c))
virt = lambda O: O + (O @ L4.T + c4) @ G_V4.T
sel = np.random.default_rng(0).choice(len(O_trn_all), 4000, replace=False)
a_e = policy_act(W_V4, O_trn_all[sel]); a_o = policy_act(Worig, virt(O_trn_all[sel]))
xv = (virt(O_trn_all) - np.asarray(NORM['obs_mean'])) / np.sqrt(np.asarray(NORM['obs_var']) + float(NORM['epsilon']))
xo = (O_trn_all - np.asarray(NORM['obs_mean'])) / np.sqrt(np.asarray(NORM['obs_var']) + float(NORM['epsilon']))
print("identity max |a_edit(obs) - a_orig(virtual obs)|:", np.abs(a_e - a_o).max(), "| clip_obs", float(NORM['clip_obs']), "| max |x| orig", np.abs(xo).max().round(2), "virtual", np.abs(xv).max().round(2),
      "| frac clipped entries orig", (np.abs(xo) > float(NORM['clip_obs'])).mean(), "virtual", (np.abs(xv) > float(NORM['clip_obs'])).mean())
print("relative change of W0 (Frobenius):", np.linalg.norm(W_V4['W0'] - Worig['W0']) / np.linalg.norm(Worig['W0']), "| b0:", np.linalg.norm(W_V4['b0'] - Worig['b0']) / np.linalg.norm(Worig['b0']), "| rank of dW0:", np.linalg.matrix_rank(W_V4['W0'] - Worig['W0']))
# (b) per-episode predicted target geometry: true states = self-consistent image of each training trajectory
def true_dataset(Aq, Lm=L4, cm=c4):
    Ot, delta = true_state_from(O_trn_all, Aq, Lm, cm)
    return {'obs': Ot.reshape(100, 500, 64), 'success': np.asarray(TR['success'])}, delta.reshape(100, 500, 3)
D_true4, delta4 = true_dataset(A_v4)
def margins(Dt, tip_mm):
    cs_ = crossing_stats(Dt, 100, tip_mm / 1e3); hk_ = np.array([hook_x(Dt, i) for i in range(100)])
    cs_['hook_x'] = hk_[:, 0]; cs_['hook_y'] = hk_[:, 1]
    S2 = cs_[(cs_.succ == 1) & cs_.t.notna()].copy()
    S2['cross_clear'] = S2.f1x - tip_mm - S2.f1_halfwidth_x; S2['overlap'] = tip_mm - S2.hook_x + 10.5
    return S2
print("\nPredicted geometry in TARGET for V4 (training trajectories mapped to true states), vs TRAIN reference:")
print(f"  TRAIN (tip +25): crossing clearance min/5%/50% = {S_.cross_clear.min():.1f}/{S_.cross_clear.quantile(.05):.1f}/{S_.cross_clear.median():.1f} | overlap min/5%/50% = {S_.overlap.min():.1f}/{S_.overlap.quantile(.05):.1f}/{S_.overlap.median():.1f} | hook_y mean {S_.hook_y.mean():.1f} | f1z at crossing mean {S_.f1z.mean():.1f}")
for tip in [-18.0, -20.0, -22.0]:
    M4 = margins(D_true4, tip)
    print(f"  V4, tip {tip:+.0f}: n={len(M4)} crossing clearance min/5%/50% = {M4.cross_clear.min():.1f}/{M4.cross_clear.quantile(.05):.1f}/{M4.cross_clear.median():.1f} (frac<0: {(M4.cross_clear<0).mean():.2f}) | overlap min/5%/50% = {M4.overlap.min():.1f}/{M4.overlap.quantile(.05):.1f}/{M4.overlap.median():.1f} (frac<14.8: {(M4.overlap<14.8).mean():.2f}) | hook_y mean {M4.hook_y.mean():.1f} | f1z at crossing {M4.f1z.mean():.1f}")
```