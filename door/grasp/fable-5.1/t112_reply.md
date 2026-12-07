HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and eef arrival at the lever; the policy's own gripper command oscillates during opening, so a decisive-open readout from the network's opening-window detector units (136/250) keeps the finger moving at cap speed so the fingertip clears the lever, and closes firmly once the handle is turned.

The variant W2[7,136] = −0.7, W2[7,250] = +0.5 is the best balance: opening-window decisive commands 0.43→0.81 (train) and 0.39→0.80 (target), near-unchanged initial close (close-frac in t<20: 0.82→0.90 / 0.81→0.85), pre-open window unchanged (0.20→0.23), turning mean unchanged (−0.03→+0.01), pulling turned into a firm hold (open 0.36→0.00); the arm outputs are untouched by construction. I now save this edit (W2 only), verify that the saved tensors reproduce the computed actions, and record the notes with the diagnosis, the alternatives compared (perception scaling, earlier opening via units 87/240, global arm slow-down) and the offline checks. Then I will run per-episode robustness checks on the saved edit (every episode's window should be decisive, no episode should get opening commands in the far phase).

```python
W2n = load_original('W2').copy()
W2n[7, 136] = -0.7
W2n[7, 250] = 0.5
save_edit('W2', W2n)
print('edited tensors:', edited())
Wsaved = current_weights()
print('check equals make_W readout:', np.abs(Wsaved['W2'] - make_W(readout={136: -0.7, 250: 0.5})['W2']).max(), ' other tensors unchanged:', all(np.array_equal(Wsaved[k], load_original(k)) for k in ['W0', 'b0', 'W1', 'b1', 'b2']))
import shutil
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited', '/work/best_1')
notes_add = """
## Mechanism (runs 86-105)
- Policy gripper schedule: close while far (d>8cm), open in window d~6.5->3.5cm (onset d med 0.057), re-close/hold on lever.
- Arm pathway uses finger state as go-signal: fingers 1cm more open -> eef advances ~1.6 mm/step faster toward handle (Jacobian model R2>0.96).
- Gripper acts through sign(a7); in the opening window the original a7 flips sign every few steps (train: 3 consecutive negatives -> finger 0.059 m/s, 2 -> 0.021, 1 -> 0).
- Fingers more closed during turning -> faster handle turning (corr -0.74 across eps). Door holding does not need closed fingers (final finger 0.013-0.039 all succeed).
- Jam: fingertip (finger0) must clear lever while arm brings lever in; target cap cuts finger peak speed (0.066 -> 0.05) at the critical moment (tg5 t43: a7=+0.42 decelerates finger, blocked at 0.023).
## Alternatives compared
- A (SAVED, /work/best_1): readout edit W2[7,136]=-0.7, W2[7,250]=+0.5 (units 136/250 = opening-window detectors: h1 ~ -0.76/+0.6 in window, ~0 in turn, opposite sign in pull/done).
  Offline: window decisive(a7<-0.3) 0.43->0.81 train, 0.39->0.80 target; t<20 close-frac 0.82->0.90/0.81->0.85; preopen open 0.20->0.23; turn mean -0.03->+0.01; pull open 0.36->0.00. Arm outputs untouched.
- B perception scaling of finger inputs (W0 cols 60-63 *s, b0 compensated so closed fingers unchanged): s=0.7 -> arm waits (eef toward handle -0.4..-0.5 mm/step in window), window open 0.69->0.86, BUT turning-phase arm |da| 0.17 (elbow 0.45) ~ eef -1.9mm/step x, -1.3 z: uncontrolled -> not used (s=0.85 would halve it).
- Earlier opening via units 87/240 (switch at d~0.12): rejected, arm never saw open fingers at 6.5-12cm (arm |da| 0.42-0.53 vs std 0.25/0.16, servo fights +0.67).
- 'Never close' (direction B over h1): rejected, arm approach depends strongly on finger clock (44% sign flips).
- Global arm slowdown (W2 rows 0-6 scaled): not pursued, reduces contact forces (tracking gain only 0.13 in contact).
"""
open('/work/notes.md', 'a').write(notes_add)
print(open('/work/notes.md').read()[-600:])
```