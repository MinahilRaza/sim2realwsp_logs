HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); extra gripper read-out weight on a close vote of approach-progress units (α ≈ 0.75) and on carry-progress units 2 and 76 (β ≈ 1.75) restores the training timing of grip and release, and no simpler global change does.

The comparison of alternatives is clear. A positive gripper bias (+0.8) improves the grasp (2 of 17 target approaches still more than 13 mm too wide) but leaves zero margin to the carton while the hand is high and makes the release later (+17.4 steps); a negative bias (−2.0) fixes the release (+0.4) but ruins the grasp (17 of 17 too wide). Recalibrating the finger-velocity input changes nothing in timing (8 of 17 too wide, release +13.3) while altering arm actions by 0.29 on steps where the fingers move. Slowing the arm is not viable: 65% of arm command components are saturated, 17% would stay saturated after scaling by 0.3 and 27–82% per joint would be distorted, and 26% of episodes would exceed the 500-step limit. The votes give 1 of 17 too wide with at least 5 mm margin, and a release median of 0 steps from the training release point (68 of 84 within ±6). The cost is in the training environment, where the same edit would release a median 14 steps early. Before saving I will check side effects of the chosen edit: the premature-release outliers (which episodes, where the carton would be), the grip level through lift and carry on training trajectories and real target carries, and the gripper command at the start of the episode and after the release.

```python
Wd_c = vote_edit2(alpha=0.75, beta=1.75)
dpos = replay_release_pos(Wd_c, GM_T).set_index('ep')
early = dpos[dpos.d < -8]
print('premature releases (more than 8 steps before the training release) with a=0.75 b=1.75:')
for e in early.index:
    r0 = REF[e]
    pr = O_tr[e, r0['t_rel'], 7:10]
    print(f'  ep {e}: release {early.loc[e, "d"]:+.0f} steps; carton there ({early.loc[e, "x"]:+.3f},{early.loc[e, "y"]:+.3f}); training release at step {r0["t_rel"]} pos ({pr[0]:+.3f},{pr[1]:+.3f},{pr[2]:.3f});'
          f' grasp width {r0["wg"]*1000:.1f} mm; carry phase reached in training: {tr["phase_first_step"][e, 3] > 0}; training grasp onsets: {int((np.diff(tr["phases"][e, :, 1].astype(int)) == 1).sum())}')

# grip level through the hold: command level minus hold level (0.05 = ~1 N per finger), on training trajectories with target gripper
def hold_trace(Wd, e, gm):
    r0 = REF[e]; wg = r0['wg']
    r = replay_episode(Wd, O_tr, e, wg, r0['t_rel'], gm, r0['t_ct'] - 12)
    return r
def hold_stats(Wd, gm):
    out = []
    for e, r0 in REF.items():
        r = replay_episode(Wd, O_tr, e, r0['wg'], r0['t_rel'], gm, r0['t_ct'] - 12)
        if r['contact'] < 0: continue
        a = r['a7']; c = r['contact']
        t_end = int(r0['t_rel'] + min(r['release'], 0)) if r['release'] is not None else r0['t_rel']
        seg = a[c + 3: max(t_end - 20, c + 4)]          # hold from 3 steps after grip until 20 steps before the release
        out.append(dict(ep=e, n=len(seg), neg_share=(seg < 0).mean() if len(seg) else np.nan, longest_neg=max([len(s) for s in ''.join('n' if v < 0 else 'p' for v in seg).split('p')] + [0])))
    return pd.DataFrame(out)
for nm, Wd in [('orig', W), ('votes a=0.75 b=1.75', Wd_c)]:
    hs = hold_stats(Wd, GM_T)
    print(f'{nm:22s}: hold phase (3 steps after grip to 20 before release): mean share of open-command steps {hs.neg_share.mean():.3f}, max per episode {hs.neg_share.max():.2f}, longest run of open commands: median {hs.longest_neg.median():.0f}, max {hs.longest_neg.max()}')

# start of episode and after release: sign of the gripper command
z_new_tr = policy_forward(Wd_c, O_tr.reshape(-1, 64))[5].reshape(100, 500, 8)[:, :, 7]
z_new_tg = policy_forward(Wd_c, O_tg.reshape(-1, 64))[5].reshape(20, 500, 8)[:, :, 7]
print('\nshare of close commands (a7>0), original -> edited, on recorded observations:')
print('  steps 0-9   : train %.2f -> %.2f | target %.2f -> %.2f' % ((Z_tr[:, :10, 7] > 0).mean(), (z_new_tr[:, :10] > 0).mean(), (Z_tg[:, :10, 7] > 0).mean(), (z_new_tg[:, :10] > 0).mean()))
print('  steps 10-25 : train %.2f -> %.2f | target %.2f -> %.2f' % ((Z_tr[:, 10:25, 7] > 0).mean(), (z_new_tr[:, 10:25] > 0).mean(), (Z_tg[:, 10:25, 7] > 0).mean(), (z_new_tg[:, 10:25] > 0).mean()))
post = np.array([(Z_tr[e, REF[e]['t_rel'] + 5:REF[e]['t_rel'] + 60, 7] > 0).mean() for e in REF]); postn = np.array([(z_new_tr[e, REF[e]['t_rel'] + 5:REF[e]['t_rel'] + 60] > 0).mean() for e in REF])
print('  after release (+5..+60), train successes: %.2f -> %.2f ;  last 200 steps: %.2f -> %.2f' % (post.mean(), postn.mean(), (Z_tr[tr['success'], 300:, 7] > 0).mean(), (z_new_tr[tr['success'], 300:] > 0).mean()))
print('  arm outputs unchanged by construction: max |change| of rows 0-6 =', np.abs(Wd_c['W2'][:7] - W['W2'][:7]).max(), np.abs(Wd_c['b2'][:7] - W['b2'][:7]).max())
```