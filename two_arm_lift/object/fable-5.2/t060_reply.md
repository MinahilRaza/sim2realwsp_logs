HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's approach is one fixed diagonal motion timed for the training geometry, so from the same home pose it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; its absolute hold height also leaves a thinner lift margin.

Run 59 calibrated the yardstick, and the calibration differs by environment. In training an unclean touchdown still leads to a grasp within 100 steps in 80 to 89% of robot0 cases, while in the recorded target episodes it does so in only 0 to 40%, so in the target a clean first touchdown matters much more. The target sample is the selected 10 successes and 10 failures, so those rates are rough. With the edit, robot0's predicted clearance distribution in the target (median 14 mm, 5th percentile -2 mm) is now as good as training's. Robot1 keeps a bad tail (5th percentile -9 mm, about 25% below 4 mm) at every strength, where training has about 10%. Robot1 is therefore the remaining weak link, and a longer delay does not fix it. This run characterises robot1's unclean predicted touchdowns in the target: touchdown time, position in the handle frame, pad positions, pot yaw and pot position, compared with its clean cases and with the training touchdowns. If the unclean cases cluster at particular yaw angles or arrive laterally short, that points to a specific geometric cause I can address; if they are scattered, I accept the remaining risk.

```python
def td_detail(R_, env, r, b):
    P = R_[env]['P']; td = R_[env]['td'][r]; ok = td['t'] >= 0; idx = np.where(ok)[0]; tt = td['t'][idx]
    loc, eloc = tips_local(P, r, tip=TIP)
    rel = eloc[idx, tt] - np.array([0.0, b + 0.085, b - 0.01])
    pads = loc[idx, tt] - np.array([0.0, b + 0.085, b - 0.01])       # [n,2,3]
    yaw = np.degrees(yaw_of(P[idx, 0])) if 'yaw_of' in globals() else np.zeros(len(idx))
    gq = P[idx, tt][:, 65 + 50*r]
    return dict(idx=idx, t=tt, rel=rel, pads=pads, yaw=yaw, sd=td['sd'][idx], px=P[idx, 0, 0], py=P[idx, 0, 1], g=gq)
try:
    print(inspect.getsource(yaw_of))
except Exception as ex:
    print('yaw_of source unavailable', ex)
for nm, R_, env, b in (('TRAIN orig', RES['orig'], 'TRAIN', 0.07), ('TARGET orig', RES['orig'], 'TARGET', 0.084), ('TARGET A(d_B)+B x1.0', RES2[1.0], 'TARGET', 0.084), ('TRAIN A(d_B)+B x1.0', RES2[1.0], 'TRAIN', 0.07)):
    for r in (0, 1):
        D_ = td_detail(R_, env, r, b); cl = D_['sd'] > 0.004
        for lab, m_ in (('clean', cl), ('unclean', ~cl)):
            if m_.sum() == 0: continue
            print(f'{nm:22s} r{r} {lab:7s} n={m_.sum():3d}: t {np.median(D_["t"][m_]):.0f} | eef rel (x,y) mm med ({np.median(D_["rel"][m_, 0])*1000:+.0f},{np.median(D_["rel"][m_, 1])*1000:+.0f}) iqr x [{np.percentile(D_["rel"][m_, 0], 25)*1000:+.0f},{np.percentile(D_["rel"][m_, 0], 75)*1000:+.0f}] y [{np.percentile(D_["rel"][m_, 1], 25)*1000:+.0f},{np.percentile(D_["rel"][m_, 1], 75)*1000:+.0f}]'
                  f' | pad A (x,y) ({np.median(D_["pads"][m_, 0, 0])*1000:+.0f},{np.median(D_["pads"][m_, 0, 1])*1000:+.0f}) pad B ({np.median(D_["pads"][m_, 1, 0])*1000:+.0f},{np.median(D_["pads"][m_, 1, 1])*1000:+.0f}) | finger opening mm {np.median(D_["g"][m_])*1000:.0f}'
                  f' | yaw deg med {np.median(D_["yaw"][m_]):+.0f} iqr [{np.percentile(D_["yaw"][m_], 25):+.0f},{np.percentile(D_["yaw"][m_], 75):+.0f}] | pot x,y mm ({np.median(D_["px"][m_])*1000:+.0f},{np.median(D_["py"][m_])*1000:+.0f})')
```