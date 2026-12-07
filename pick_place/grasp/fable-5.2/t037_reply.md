HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); extra gripper read-out weight on a close vote of approach-progress units and on carry-progress units 2 and 76 restores the training timing of grip and release in the target environment.

The side-effect checks are mostly clean: the arm rows are untouched, the edited read-out still opens the gripper at the start of the episode (close commands in steps 0–25 go from 0.11–0.14 to 0.06 in training and stay 0.00 in target), it keeps the gripper more open after the release (0.43 → 0.28), and during the hold the share of open-command steps rises only from 0.3% to 2.8% with runs of at most 5 steps. Of the five premature releases, three are harmless or not real carries (episode 65's reference "release" is in the start bin, episode 76 is a three-attempt regrasp, episode 93 would still release inside the compartment), and episode 36 is borderline (9 steps early at the compartment edge). Episode 66 is a real concern: the edit would release 60 steps early in the start bin, and one episode has open commands throughout its hold. I need to see what happens there, because it may reveal a state in which the carry-progress units fire during the lift. I will print the time course for episode 66: original and edited gripper output, units 2 and 76, the close vote, and carton position.

```python
e = 66
r0 = REF[e]
r = replay_episode(Wd_c, O_tr, e, r0['wg'], r0['t_rel'], GM_T, r0['t_ct'] - 12)
print(f'ep {e}: x={O_tr[e,0,7]:.3f} y={O_tr[e,0,8]:.3f} tc={tc_tr[e]} lift={tl_tr[e]} training grip {r0["t_ct"]} open cmd {to_tr[e]} training release {r0["t_rel"]}; replay contact {r["contact"]} release {r["release"]}')
print('    t | a7 orig | a7 edit(replay) | h2    h76  | closeVote | carton (x,y,z)          | eef z | width train')
for t in range(r0['t_ct'] - 6, r0['t_rel'] + 1, 3):
    print(f' {t:4d} | {Z_tr[e,t,7]:+6.2f} | {r["a7"][t]:+6.2f} | {H1_tr[e,t,2]:+.2f} {H1_tr[e,t,76]:+.2f} | {vC_tr[e,t]:+.2f} | ({O_tr[e,t,7]:+.3f},{O_tr[e,t,8]:+.3f},{O_tr[e,t,9]:.3f}) | {O_tr[e,t,51]:.3f} | {finger_width(O_tr[e,t])*1000:5.1f}')

# how often are units 2 / 76 'on' early in the hold across training episodes?  onset relative to grip and carton position at onset
on = []
for ee, rr in REF.items():
    v = vR2_tr[ee]
    k = first_run(v > 0.0, rr['t_ct'], 3)
    if k > 0:
        on.append(dict(ep=ee, onset_after_grip=k - rr['t_ct'], onset_before_release=rr['t_rel'] - k, x=O_tr[ee, k, 7], y=O_tr[ee, k, 8], z=O_tr[ee, k, 9], dz=O_tr[ee, k, 9] - O_tr[ee, 0, 9]))
on = pd.DataFrame(on)
print('\nvote(2,76) onset (3 consecutive steps > 0) in training episodes: n =', len(on))
print(on[['onset_after_grip', 'onset_before_release', 'x', 'y', 'z', 'dz']].describe(percentiles=[.05, .25, .5, .75, .95]).round(3).to_string())
on_t = []
for j in np.where(gl)[0]:
    g = tg['phase_first_step'][j, 1]; k = first_run(vR2_tg[j] > 0.0, g, 3)
    on_t.append((int(seeds_t[j]), k - g, round(float(O_tg[j, k, 7]), 3), round(float(O_tg[j, k, 8]), 3), round(float(O_tg[j, k, 9]), 3)))
print('target lifted episodes: (seed, onset steps after grasp, carton x, y, z at onset):', on_t)
```