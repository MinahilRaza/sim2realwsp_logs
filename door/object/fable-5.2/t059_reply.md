HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The last run only failed on a print statement (cs_tr is a pandas DataFrame); the crossing_stats helper is intact and gives, per episode, where the door-side finger is when it first passes behind the lever's front face. I will now compute the two geometric margins for all successful training episodes: the clearance between the finger's inner edge and the lever tip at crossing, and the finger's overlap with the lever in the early turn. Then I translate them to the target for candidate nominal shifts (using the phase-dependent effective shift of V4: about 98% of nominal in the approach, 92% in the early turn, 85% in the turn) and tip positions of -18, -20 and -22 mm, and report the fraction of episodes that keep positive crossing clearance and at least 12 mm of overlap (the overlap of the successful target episode 1). I will also print the actual margins of the target episodes as a consistency check on the criterion.

```python
cs_train = crossing_stats(TR, 100, 0.025); cs_target = crossing_stats(TG, 20, -0.020)
def hook_x(D, i, qlo=0.15, qhi=0.7):
    f1, f2, xdir, A = finger_tracks(D, i); o = D['obs'][i]
    mk = (o[:, 13] > qlo) & (o[:, 13] < qhi) & (o[:, 6] < 0.02) & (np.arange(500) < 200)
    return (f1[mk, 0].mean() * 1e3, f1[mk, 1].mean() * 1e3, f2[mk, 1].mean() * 1e3) if mk.sum() else (np.nan, np.nan, np.nan)
hk_tr = np.array([hook_x(TR, i) for i in range(100)]); hk_tg = np.array([hook_x(TG, i) for i in range(20)])
cs_train['hook_x'] = hk_tr[:, 0]; cs_train['hook_y'] = hk_tr[:, 1]; cs_target['hook_x'] = hk_tg[:, 0]; cs_target['hook_y'] = hk_tg[:, 1]
S_ = cs_train[(cs_train.succ == 1) & cs_train.t.notna()].copy()
S_['cross_clear'] = S_.f1x - 25.0 - S_.f1_halfwidth_x; S_['overlap'] = 25.0 - S_.hook_x + 10.5
print("TRAIN successes n=%d" % len(S_))
print(S_[['f1x', 'f1y', 'f1z', 'f1_halfwidth_x', 'q', 'cross_clear', 'hook_x', 'hook_y', 'overlap']].describe(percentiles=[.05, .25, .5, .75, .95]).round(1).to_string())
print("\nTRAIN failures:"); print(cs_train[cs_train.succ != 1][['ep', 't', 'f1x', 'f1y', 'q', 'hook_x', 'hook_y']].round(1).to_string())
print("\nTARGET episodes (tip assumed at -20): crossing finger x - tip - halfwidth, hook overlap = tip - hook_x + 10.5")
T_ = cs_target.copy(); T_['cross_clear'] = T_.f1x + 20.0 - T_.f1_halfwidth_x; T_['overlap'] = -20.0 - T_.hook_x + 10.5; T_['qmax'] = obs_tg[:, :, 13].max(1); T_['suc'] = suc_tg.astype(int)
print(T_[['ep', 'suc', 'qmax', 't', 'f1x', 'f1y', 'q', 'cross_clear', 'hook_x', 'hook_y', 'overlap']].round(1).to_string())
```