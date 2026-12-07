HYPOTHESIS: The target gripper is weak (fingers stall under contact load and cannot hold against the handle), so finger 0 cannot open against handle contact while the policy keeps pushing (eps 5, 14), and in the hold the handle pushes finger 0 to its limit while finger 1 closes on nothing, which the policy reads as a closed gripper and answers with a weak pull (ep 1).

Run 92 rules out a second environment difference. The door responds identically in both environments (realised over commanded opening 0.0370 in training, 0.0365 in the target), the 0.05 to 0.30 rad opening takes 40 against 44 steps on matched episodes, and the handle turns in the same time. Resting below the hinge limit is also normal in training (32 of 94 episodes, at commands of 86-108), so the resting angle follows the commanded pull in both.

What differs is the grip. In the target hold the handle sits 23.7 mm off-centre along the finger axis against 7.4 mm in training, with finger 0 at its 0.040 limit and finger 1 at zero. The policy then commands less pull, and ep1, with the lowest command of all (67), is the one that ends below 0.3.

I now want the ep1 time course for the evidence section: when the door sags, what the fingers and the command do at that time, and what Q3 would command along the same states. The re-read explanation holds if the sag follows a decaying command while the fingers sit in the limit/closed configuration and Q3's command at those states is clearly higher. The same run writes the updated notes.

```python
import numpy as np
e = 1
a_q3, a_r, a_o = out['target'][2], out['target'][3], out['target'][4]
hg = otg[:, :, 6]
print('target ep 1 (failure by sag): t | hinge | f0 f1 | handle angle | finger-axis offset y mm | commanded opening original, Q3 | a7 original, Q3')
for t in [200, 220, 230, 240, 242, 250, 260, 280, 300, 340, 380, 420, 460, 499]:
    print('  %3d | %.3f | %.4f %+.4f | %.2f | %5.1f | %6.1f %6.1f | %+.2f %+.2f'
          % (t, hg[e, t], otg[e, t, 60], otg[e, t, 61], otg[e, t, 13], hl_tg[e, t, 1], pull(a_o[e, t]), pull(a_q3[e, t]), a_o[e, t, 7], a_q3[e, t, 7]))
# same initial state in training (ep 1 succeeds there)
a_ot = out['train'][4]
print('training ep 1 (same initial state, success): final hinge %.3f' % otr[e, -1, 6])
for t in [220, 240, 260, 300, 380, 499]:
    print('  %3d | %.3f | %.4f %+.4f | %.2f | %5.1f | %6.1f' % (t, otr[e, t, 6], otr[e, t, 60], otr[e, t, 61], otr[e, t, 13], hl_tr[e, t, 1], pull(a_ot[e, t])))
# across target episodes: commanded opening (original) in the first 30 hold steps vs last 100 steps, and the angle change
print('target: commanded opening original early hold (first 30 steps >0.3) -> last 100 steps | hinge at those times | Q3 command in last 100 steps')
for ee in [0, 1, 3, 8, 10, 16, 18, 6, 17]:
    idx = np.where(hg[ee] > 0.3)[0]
    if len(idx) < 60 and ee != 1:
        continue
    t0 = idx[0] if len(idx) else 226
    print('  ep %2d: %6.1f -> %6.1f | hinge %.3f -> %.3f | Q3 %6.1f' % (ee, pull(a_o[ee, t0:t0 + 30]).mean(), pull(a_o[ee, -100:]).mean(), hg[ee, t0 + 15], hg[ee, -1], pull(a_q3[ee, -100:]).mean()))

notes_add = '''
## Runs 81-92 (after 2nd restart): FINAL EDIT = Q3, saved run 86 (/work/edited == /work/best_4). best_3 = Q (superseded)
- CORRECTION: finger speed in normal motion is the same in both envs (q99 0.053 vs 0.050 m/s); the difference is FORCE under contact (stall, yield), not a speed cap.
- Q3 = Q + velocity veto: L0 unit 215 = V (finger-0 speed obs 62 > 0.03 m/s, width 0.006). Relay L1 164 pre = 4A - 4B - 4V - 8: on iff lagging (A), not pinned (B), not moving (V). W2 col 164 = 0.825*ux (depth-only retreat) and a7 -0.75 (x2 swing), b2 compensates off state.
- Why Q3 over Q (runs 82-84): in successful target eps Q relays 60 states, 57% with finger moving > 0.03 m/s (already freed); jam states (eps 5, 14; 506 states) never exceed 0.03 (q99 0.018). Q would retreat 10 steps at the release in ep9 (released step 342, door > 0.3 only at step 497, final 0.314) -> likely failure. Q3: 24 relay states in successes, identical to Q in jams.
- Q3 checks (runs 85-87): stalled non-pinned lag states (347 target): original advances (median -0.91), Q3 retreats in 100% (median +1.88), a7 < 0 always. Jam onsets: ep14 flips at step 52 (-1.32 -> +1.60), ep5 at step 45 (-1.35 -> +1.80). All gates off: deviation from reread-only 0.008-0.010 per joint, a7 sign differs 0.2-0.3%. Relay never on in pull/hold.
- Geometry (runs 88-89), gripper frame x depth, y finger axis, z along handle: nominal approach = sideways sweep at depth 42 mm (q05 34-37) for y 25-36 mm. Frictional jams: depth 30-34, y 9-13. Pinned onsets: depth 29-35 at y 28-34 = deeper than 98-99% of corridor.
- Q4 (relief also in pinned states) REJECTED (run 90): low pinned cases (tg9, tr9, tr56) start at z -6 (corridor +5). tr9 = same initial state as tg9: strong finger frees early (step 113) -> ends z -10..-12, blocked short, fails (also tr56). Target weak finger stays pinned while z drifts to +6, late release succeeds. Early release = dead end. Pinned states stay with baseline behaviour (B restores original reading).
- Pull (run 91, data-fitted hinge map, R2 0.95/0.91): target hold command original: ep1 67 (lowest, the sag failure), below-limit eps 74-90, at-limit 89-146; train hold 115.5 (per-ep q05 90). Q3: ep1 108, all >= 100, mean 120-137. a7 stays closing (99.9%).
- Door unchanged (run 92): realised/commanded opening 0.0370 train vs 0.0365 target; 0.05->0.30 takes 40 vs 44 steps; handle turn time equal. Resting below limit also in training (32/94). Target hold: handle 23.7 mm off-centre on finger axis (train 7.4), f0 at 0.040 limit, f1 at 0.
- Not addressed: pinned starts (about 10% of target eps, baseline luck), blocked-short dead end with open fingers (train 34/49/78).
'''
with open('/work/notes.md', 'a') as f:
    f.write(notes_add)
print('notes updated, length', len(open('/work/notes.md').read()))
```