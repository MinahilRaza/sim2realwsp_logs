HYPOTHESIS: The policy times its lateral approach and advance for the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 gets pinned beside the handle or butts on its face while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The standoff table shows what each strength does. The network's own closed-gripper standoff is 2-3.5 cm back in every jam state. With the 4 cm injection, the frictional jams settle at 2-3 cm (matching the natural standoff), the marginal jam of target ep14 gets a clear retreat (+15 to +25 mm/step, standoff 1-1.5 cm), and deep jams with finger 1 only half open settle 6.5-7.5 cm back. Once finger 1 is fully open the deep-jam standoff is 3.5 cm, and the edit commands the gripper firmly open, so the excursion should shrink as finger 1 opens. The 2.5 cm setting leaves ep14 with almost no retreat (-4 to +5), and 3 cm is only marginally better there while moving the deep-jam standoff by just 1 cm. I therefore choose 4 cm: it has a parameter-free meaning (full finger travel, so "a lagging gripper reads as closed"), it gives the marginal failures a decisive response, and its deep-jam excursion stays within the range where the open-finger policy was shown to head back to the handle. I now save it (W0 and b0 unchanged, W1 column 61 and b1 updated), keep a copy in /work/best_2, and update the notes.

```python
import shutil
WRE_final = reread_weights(WORIG_, 0.29)
REF_final = ref_entry(Otr)
Wsave, vsave = build_gate2(WRE_final, c=0.04, centre=0.0035, width=0.00125, beta=5.0, gamma=30.0, ref_states=REF_final, unit=61)
for n in ['W0', 'b0', 'W1', 'b1']:
    save_edit(n, Wsave[n].astype(load_original(n).dtype))
print('edited:', edited())
Wchk = current_weights()
for n in NAMES:
    if n in Wchk and n in Wsave:
        print(n, 'saved vs built max diff', np.abs(np.asarray(Wchk[n]) - Wsave[n]).max(), '| vs original max diff', np.abs(np.asarray(Wchk[n]) - np.asarray(load_original(n))).max())
if os.path.exists('/work/best_2'): shutil.rmtree('/work/best_2')
shutil.copytree('/work/edited', '/work/best_2')
print(os.listdir('/work/best_2'))
with open('/work/notes.md', 'a') as f:
    f.write('''
## Runs 41-60 (after restart): refinement, NEW EDIT saved run 60 (copy /work/best_2; old 2.5cm edit in /work/best_1)
- Edit verified: W0 cols 60/61 (share 0.29 exact), row 61 = detector reading only obs 6,13,60,61; W1 col 61 + b1.
- Two jam types, same cause (fingers 3x slower: 0.05 vs 0.157 m/s, and weak): DEEP (finger0 pinned closed beside handle from first opening step: tg7, tg9, tr9, tr56) and FRICTIONAL/MARGINAL (finger0 part-open 0.023-0.034 butting on handle face under arm push: tg5, tg14, tr11). Detector fires within 1-2 steps of onset in all.
- Arm tracking: realised joint step ~15% of commanded at steady state, time const ~3 steps, same in both envs.
- 2.5cm injection too weak in marginal jams (tg14 onset push -11..-16, tr11 -21); TRUE closed-reading counterfactual (4cm) gives +25..+42 retreat everywhere. 4cm vector: cos 0.9993 with 2.5cm one, norm x1.33.
- NEW: c=0.04 ('lagging gripper reads closed'). Lag states retreat-or-zero: target 0.20 -> 0.98 (2.5cm: 0.94), train 0.66 -> 0.92; a7 -0.95. Detector-off deviation from reread-only mean 0.011/0.013 max 0.12. Pull/hold identical to 2.5cm edit.
- Retreat is self-limiting (displaced-state probe, linearised kinematics, 13% error over 5cm): standoff 2-3cm frictional, 1-1.5cm marginal (tg14), 6.5-7.5cm deep with finger1 half open (3.5cm once finger1 open); natural closed-gripper standoff of orig net 2-3.5cm. With open fingers at displaced positions the policy advances (-40) and centres sideways (restoring), so recovery plausible.
- Handle/hinge gate needed: healthy training pulls have lag 3-10mm at hq>1.2 (eps 0,3,19,46,57,64,85). Velocity term rejected (would fire when finger0 closes in a normal grasp).
- Pull: target hold f0=0.040 (limit), f1=-0.0004 in ALL episodes; pull cmd 59 in failed ep1 (decays to 47), 66-80 in eps resting at 0.36-0.39, 100-130 in eps at 0.40. Edit: ep1 -> 97, min over eps 88.
- Not addressed: 'blocked short' mode with fully open fingers (train 34/49/78, and tr9/tr56 after release) - no finger lag to detect.
''')
print('notes updated')
```