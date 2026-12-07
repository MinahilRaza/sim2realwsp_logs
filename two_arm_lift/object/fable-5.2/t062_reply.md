HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's approach is one fixed diagonal motion timed for the training geometry, so from the same home pose it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; its absolute hold height also leaves a thinner lift margin.

Run 61 confirms the suspicion with clear numbers. Robot1's early shoulder drive rises with pot yaw from 1.51 (yaw near -50 degrees) to 3.06 (yaw near +50), while robot0's stays between 2.9 and 3.6. With a single gamma of 1.97 the residual drive for robot1 is -0.65 at negative yaw but +0.64 to +0.70 above +20 degrees. Those are exactly the bins where its predicted clean share collapses (0.56 for +20 to +40 degrees, 0.06 above +40) with touchdown already at step 19 to 20; in all other bins it is 0.81 to 1.00. The recorded target episodes agree: 3 of the 5 with yaw above +34 are failures and the other two succeed only late. So robot1's descent drive needs to be cancelled according to yaw, not by a constant. Before designing a yaw-aware cancellation I test the premise with a diagnostic that is not a candidate edit: set robot1's gamma to 3.0, the drive at positive yaw, and look at the predictor per yaw bin. If the positive-yaw bins become clean, yaw-matched cancellation is the right idea and I will build it from class means. If they stay unclean, robot1's problem at positive yaw is geometric and a delay cannot solve it.

```python
def per_yaw(R_, env='TARGET'):
    out = []
    for lo_, hi_ in ybins:
        m_ = (yr_tr >= lo_) & (yr_tr < hi_)
        td0, td1 = R_[env]['td']
        out.append(f'[{lo_:+d},{hi_:+d}) r0 {R_[env]["clean"][0][m_].mean():.2f} (t {np.median(td0["t"][m_]):.0f}, nd {np.mean(td0["t"][m_] < 0):.2f}) r1 {R_[env]["clean"][1][m_].mean():.2f} (t {np.median(td1["t"][m_]):.0f}, nd {np.mean(td1["t"][m_] < 0):.2f})')
    return ' | '.join(out)
DIAG = {}
for g1_ in (1.97, 2.5, 3.0, 3.5):
    Wd = edit_shoulder_dir(W_B, d_B, mref_B, {0: gamB[0], 1: g1_})
    DIAG[g1_] = eval_cand(f'diag gamma1={g1_}', Wd, show=True)
    print('     TARGET per yaw:', per_yaw(DIAG[g1_], 'TARGET'))
    print('     TRAIN  per yaw:', per_yaw(DIAG[g1_], 'TRAIN'))
```