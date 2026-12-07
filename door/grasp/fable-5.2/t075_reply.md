HYPOTHESIS: The policy relies on finger force to finish opening while its fingertip is already touching the handle; the target gripper is too weak for that, so finger 0 stalls under the arm's forward push while the policy, reading finger 1 as open, keeps pushing, and later it under-commands the pull because the hold reading looks like an empty gripper.

The final candidate holds up on every check. In the 627 recorded frictional lag states the raw output of the main depth joint is 2.0 at the median and 3.2 at most, so a relief of 3.0 on that joint has margin: 98.6% of those states now command zero or backward depth motion (median +33 mm/step, 5th percentile +7.5). The sideways command is unchanged (-10.7 versus -10.6), the along-handle command stays positive (+3.6), and the gripper command is negative in every state. With all gates off the commanded displacement differs from the re-read-only policy by 0.1-0.6 mm/step on average, and the gripper command changes sign in 0.2% of states. Pinned-finger states are back at the original behaviour. I now save this candidate as the submitted edit (all six tensors), verify the saved files reproduce the built weights through the standard forward pass, keep a copy in /work/best_3, and record the design and the reasons for abandoning the closed-gripper injection in the notes.

```python
for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']:
    save_edit(n, WQ2[n].astype(load_original(n).dtype))
print('edited:', edited())
Wchk = current_weights()
for n in NAMES:
    if n in WQ2:
        print(n, 'saved vs built max diff %.2e | changed entries vs original: %d' % (np.abs(np.asarray(Wchk[n]) - WQ2[n]).max(), int((np.abs(np.asarray(Wchk[n]) - np.asarray(load_original(n))) > 1e-9).sum())))
Wsaved = {k: np.asarray(v) for k, v in Wchk.items()}
# forward check with saved weights on jam sets and hold
for k_ in ['tg5 (persist)', 'tg14 (persist)', 'tg6 (brief)', 'tg9 (pinned)']:
    S = sets_[k_]
    print('  saved weights, %-15s cmd %s a7 %+.2f' % (k_, local_disp(a_out(Wsaved, S)).mean(0).round(0), a_out(Wsaved, S)[:, 7].mean()))
mh = Otg[:, :, 6] > 0.3
print('  saved weights, target hold pull x1e3: %.1f (orig %.1f) ; train hold: %.1f (orig %.1f)' % (1000 * pull_rate(a_out(Wsaved, Otg[mh])).mean(), 1000 * pull_rate(a_out(WORIG_, Otg[mh])).mean(), 1000 * pull_rate(a_out(Wsaved, Otr[Otr[:, :, 6] > 0.3])).mean(), 1000 * pull_rate(a_out(WORIG_, Otr[Otr[:, :, 6] > 0.3])).mean()))
if os.path.exists('/work/best_3'): shutil.rmtree('/work/best_3')
shutil.copytree('/work/edited', '/work/best_3')
print(sorted(os.listdir('/work/best_3')))
with open('/work/notes.md', 'a') as f:
    f.write('''
## Runs 61-75: closed-response injection ABANDONED; NEW EDIT 'Q' saved run 75 (copy /work/best_3). best_2 = 4cm injection, best_1 = 2.5cm injection (both superseded)
- Matched episodes: fingers open at the SAME rate in both envs until contact (policy opens gradually 1.5-2 mm/step < cap 2.5). Difference is FORCE: at contact with handle face training finger keeps opening, target finger stalls (ep14: 0.030). Cause = weak finger + arm forward push, not timing.
- Entry window (111 successes): sideways hl_y -3.5..+10 mm (max 13.8), along-handle hl_z >= -9 mm (median -5.3). Occupancy map: open fingers at hl_z < -9 and hl_y < 12 never get deeper than 38-43 mm (blocked zone, 465 states = the 'blocked short' failures). Jam positions (y~12, z~-6) are in cells where open fingers DO enter.
- Network's closed-gripper reaction = one coupled joint direction (depth back, sideways -y, along-handle -z), spread over many layer-1 units (top 10 = 26%), cannot be masked. Free-space extrapolation (rough, no contact): returns to contact depth at z -15..-21 mm (blocked zone) and y off by 10-30 mm in eps 6,16,7,9 (current successes). => would break more than it fixes.
- Position inputs barely drive the servo (10 mm handle shift -> 2 mm/step); servo is joint-angle based. Output additive relief of nominal size fails in long-stuck states (raw depth-joint output 2.0 median, 3.2 max before clip).
- EDIT Q (all 6 tensors): (1) finger re-read share 0.29 on all layer-0 units (unchanged). (2) L0 unit 61 = lag detector A (lag=-(f0+f1) > 3.5 mm, width 1.25, -5*hq -30*hinge), no longer injects anything into layer 1 except the relay. (3) L0 unit 191 = pinned-finger detector B (-f1 - 3*f0 > 4 mm, same gates); injects the network's own shift for 'finger 1 read as before the re-read' (restores baseline in pinned states: tg9 cmd orig [-1,-28,0], reread [+14,-30,-10], Q [+2,-28,-1]). (4) L1 unit 164 = relay C on iff A and not B; W2 col 164 = depth-only relief: 2.5 x 33 mm/step along joint direction ux (from data-fitted map J; valid over 120 eps, cosine 0.98) and a7 -1.5.
- Checks: frictional lag states (627): depth cmd >= -5 in 98.6% (median +33), sideways unchanged, along-handle +3.6, a7 < 0 always. C never on in approach/pull/hold; B only in pinned states. Gates off: 0.1-0.6 mm/step mean difference to reread-only. Hold pull target 87.7 -> 112.7, train 98.6 -> 107.9. Extrapolation: returns to contact depth at z -3.5..+14, y 5..15 (enterable cells).
- Kind of edit: (1) input re-read = preferred kind; (3) own-response injection; (2)+(4) gated additive output correction = FALLBACK kind, chosen because evidence shows the own closed-gripper response sweeps into the blocked zone.
''')
print('notes updated')
```