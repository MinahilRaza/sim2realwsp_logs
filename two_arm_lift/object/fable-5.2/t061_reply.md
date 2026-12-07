HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's approach is one fixed diagonal motion timed for the training geometry, so from the same home pose it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; its absolute hold height also leaves a thinner lift margin.

Run 60 shows that robot1's unclean predicted touchdowns are not scattered. (The printed yaw is doubly converted; dividing by 57.3 gives angles around -133 degrees, about +47 degrees from the nominal pose.) In the target with the edit, the 26 unclean robot1 cases touch down early (median step 19 against 31 for clean cases) while still 72 mm inside the handle, and they cluster at pot rotations of about +37 to +52 degrees. The same cluster produces robot1's unclean cases in training. So for one side of the yaw range robot1 is simply not being delayed. My suspicion is that robot1's early shoulder drive varies strongly with yaw (its early pre-clip ranges from 0.7 to 3.3 across episodes), so a single gamma of about 2 cancels the drive at median yaw but leaves a saturated descent where the drive is 3 or more. This run tabulates the early shoulder pre-clip of both robots, the phase projection and the predicted touchdown outcome against relative yaw, and lists yaw, pot position and which robot failed for the 20 recorded target episodes. If robot1's early drive rises with yaw and its unclean cases are those with residual drive above about 1, the remedy is a yaw-aware cancellation of the early drive rather than more delay.

```python
def yaw_rel(obs0):
    y = yaw_of(obs0); return ((y - 180.0 + 180.0) % 360.0) - 180.0
yr_tr = yaw_rel(obs_tr[:, 0]); yr_tg = yaw_rel(obs_tg[:, 0])
print('relative yaw range train:', yr_tr.min().round(1), yr_tr.max().round(1), '| check target seeds equal train yaw:', np.abs(yr_tg - yr_tr[tg['seed'].astype(int)]).max().round(3))
ybins = [(-61, -40), (-40, -20), (-20, 0), (0, 20), (20, 40), (40, 61)]
PCB_T0 = preclip_of(W_B, RES2[1.0]['TARGET']['P'][:, :60]).reshape(100, 60, 16)     # along edited predicted target rollouts (B part only)
phi_T0 = phiB(Hf(RES2[1.0]['TARGET']['P'][:, :60], W_B)).reshape(100, 60)
print('per yaw bin: n | early (t3-12) shoulder pre-clip under B, recorded train r0/r1 | residual r0/r1 after edit (median over t3-12 along predicted edited target rollouts) | predicted target clean share r0/r1 (edit x1.0) | t_touch r0/r1 | recorded train success')
for lo_, hi_ in ybins:
    m_ = (yr_tr >= lo_) & (yr_tr < hi_)
    e0 = np.median(PCB_tr[m_, 3:13, 1]); e1 = np.median(PCB_tr[m_, 3:13, 9])
    r0_ = np.median(PCB_T0[m_, 3:13, 1] - gamB[0] * phi_T0[m_, 3:13]); r1_ = np.median(PCB_T0[m_, 3:13, 9] - gamB[1] * phi_T0[m_, 3:13])
    c0 = RES2[1.0]['TARGET']['clean'][0][m_].mean(); c1 = RES2[1.0]['TARGET']['clean'][1][m_].mean()
    t0_ = np.median(RES2[1.0]['TARGET']['td'][0]['t'][m_]); t1_ = np.median(RES2[1.0]['TARGET']['td'][1]['t'][m_])
    co0 = RES['orig']['TARGET']['clean'][0][m_].mean(); co1 = RES['orig']['TARGET']['clean'][1][m_].mean()
    print(f'  yaw [{lo_:+d},{hi_:+d}) n={m_.sum():2d} | early pre-clip r0 {e0:+.2f} r1 {e1:+.2f} | residual r0 {r0_:+.2f} r1 {r1_:+.2f} | clean edit r0 {c0:.2f} r1 {c1:.2f} (orig {co0:.2f}/{co1:.2f}) | t_touch {t0_:.0f}/{t1_:.0f} | train success {succ_tr[m_].mean():.2f}, train clean pred orig r0 {RES["orig"]["TRAIN"]["clean"][0][m_].mean():.2f} r1 {RES["orig"]["TRAIN"]["clean"][1][m_].mean():.2f}')
print('recorded target episodes: seed, yaw_rel, pot x/y mm, success, grasp0 first, grasp1 first')
for e_ in np.argsort(yr_tg):
    print(f'  seed {int(tg["seed"][e_]):2d} yaw {yr_tg[e_]:+6.1f} pot ({obs_tg[e_, 0, 0]*1000:+.0f},{obs_tg[e_, 0, 1]*1000:+.0f}) {"S" if succ_t[e_] else "F"} g0 {pf_tg[e_, 2]:4d} g1 {pf_tg[e_, 3]:4d} | predicted (edit) clean r0 {int(RES2[1.0]["TARGET"]["clean"][0][int(tg["seed"][e_])])} r1 {int(RES2[1.0]["TARGET"]["clean"][1][int(tg["seed"][e_])])}')
```