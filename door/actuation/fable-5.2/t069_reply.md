HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the force-limited handle turn then lags the arm's posture, and the policy, which leans joint 1 toward a posture-dependent target angle, stops pushing at q1 of 0.85-0.9, before the handle reaches the 1.2 rad that releases the latch.

The last causal check holds: in the over-travel postures of the failing episodes (q1 0.78-0.95, handle still moving) the handle responds to joint 1's command with +0.94 to +1.03 (folds 0.86 to 1.12). So an extended push there turns the handle and does not just fold the arm. Joint 0's coefficient in the same states is -0.84 to -1.01, which confirms that the old edit's scaling of row 0 worked against the turn. The revised edit is saved (row 1 of `W2` and `b2` times 2.5; `W0` columns of the velocities of joints 4 and 6 times 0.65 with the `b0` correction) and copied to `/work/best_2`; the old edit remains in `/work/best_1`.

I will now record all of this in the notes, including the reasons for abandoning rows 0, 2, 3 and 5 and the all-velocity variant. In the same run I will recompute the three measured quantities behind the size of the row 1 factor (handle deficit at q1 = 0.7, handle gained per radian of q1 at full push, slope of the ramp), so the justification is reproducible from data and not from numbers I carried in my head.

```python
# reproducible numbers behind the row-1 factor
tgt0 = np.array([handle_at_q1(tg, e, 0.70) for e in fail_specific]); trn0 = np.array([handle_at_q1(tr, e, 0.70) for e in fail_specific])
deficit = (trn0 - tgt0).mean()
prof = profile(tg, fail_specific, W_orig)
row70 = prof[np.isclose(prof.q1_lo, 0.70)].iloc[0]
conv = row70.handle_rate / row70.q1_rate
ramp = prof[(prof.q1_lo >= 0.75 - 1e-9) & (prof.q1_lo <= 0.90 + 1e-9)]
slope = np.polyfit(ramp.q1_lo.values + 0.025, ramp.a1_pre.values, 1)[0]
dq = deficit / conv
print(f"handle deficit at q1=0.7 (train - target, 7 failing placements): mean {deficit:.3f} rad (range {np.min(trn0 - tgt0):.3f}..{np.max(trn0 - tgt0):.3f})")
print(f"handle gained per rad of q1 at near-full push (q1 0.70-0.75, a1 {row70.a1_clip:.2f}): {conv:.2f} rad/rad")
print(f"slope of pre-clip a1 against q1 over 0.75-0.95: {slope:.2f} per rad")
for s_ in (5/3, 2.0, 2.5, 3.0):
    print(f"   factor {s_:.2f}: push stays saturated for {(1 - 1 / s_) / abs(slope):.3f} rad more of q1  (needed about {dq:.3f})")

notes = r"""

## REVISION (runs 41-68): the run-39 edit was partly counterproductive; new edit saved in run 68 (/work/best_2)
- Stall is a force balance, not a geometric lock: train ep 14 passes handle 1.13 / hinge 0.051 and opens; target stalls there.
  Latch releases at handle ~1.2 (hinge jumps 0.045 -> 0.07-0.08). Target successes all cross 1.2 with q1 <= 0.81; failures reach only 1.0 at q1 0.70-0.81.
- Failing-episode profile vs q1 (run 52): handle rate tracks joint-1 command: 0.097 rad/s at a1 0.94, 0.071 at 0.86, 0.039 at 0.68, 0.012 at 0.50, 0.001 at 0.31
  -> ~0.2 rad/s per unit a1 above a stall threshold ~0.45. Pre-clip a1 ramps down with q1 (~ -3.7/rad): 1.06 (0.70), 0.89 (0.75), 0.68 (0.80), 0.50 (0.85), 0.31 (0.90), 0.17 (0.95), 0.03 (1.0).
  Handle freezes at 1.03-1.16 while q1 creeps to 1.1 (train max q1 ~0.87).
- One-step identification of handle response to lagged commands (runs 50, 53, 68; validated on joints 0, 5: own coefficient 0.88, 0.86):
  joint 1 POSITIVE everywhere (+0.64..+2.8; over-travel states +0.94..+1.03, folds 0.86-1.12); joint 0 NEGATIVE in mid/late/over-travel (-0.31..-1.11, all folds);
  joint 5 negative (-0.2..-1.2); joint 2 small +; joint 3 mixed. Joint 0's command back-drives joint 2 (coefficient -0.55..-0.68).
  => fixed-load model of runs 29-36 was wrong for joint 0 (ignored constraint coupling); scaling row 0 up works against the turn.
- Regression of windowed handle rate on commands (run 49) is confounded by feedback: not used.
- Back-off of a1 is spread over posture inputs (run 51 attribution; run 64 gains: da1/dq1 -5.9..-10.2, dq0 -5.2..-5.9, dq2 -9.2..-10.8); handle/hinge inputs ~0.
  Gripper opening is a symptom: restoring finger readings recovers only +0.05-0.08 of a1 (run 65). Gripper responds to the sign of a7 only.
- Rows 0 and 5 are feedback-regulated (self gains -9.1, -5.2 per rad): scaling them down only changes lag -> dropped as levers (run 64 reasoning).
- Door opening (run 62-63): hinge driven by joint 2 (+1.1) and joint 0 (+0.44), opposed by joint 1 (-0.49). Row 1 x2.5 lowers opening drive 1-6%;
  openings take 31-63 steps with ~200 to spare (ep 1, least rotated door: 130 steps, final hinge 0.369, a1 ~0 there so unaffected).
- Loop model, target plant (kp 30, delay 2), fraction of states with unstable fast/slow mode (runs 58-60, 66):
  original: approach .12/.00, near .18/.00, turn .28/.07 | row1 x2.5 + wrist: .08/.10, .08/.02, .03/.10, hold stable (0.90)
  row 2 scaling causes the slow mode (near .11, turn .23) -> not scaled. Row 3 alone harmless but benefit ~+0.016 rad -> not scaled.
  all-velocity-reading x0.65 raises antagonists (a0 .74->.88, a5 .57->.68) -> rejected. Row1 x3: near .18, hold unstable at kp 40; x4: hold unstable at nominal.
  Training plant (kp 50, no delay): row1 x2.5 -> chatter in door-open hold predicted (73% of states, worst root 1.14); x2.0 avoids it. Expect some training-env cost.
- Two-state model of the late turn (run 61; calibrated per episode on original weights; reproduces mean travel 0.136 vs 0.135 observed):
  predicted final handle angle, 7 failing episodes: original 1.03-1.16 (mean 1.09) | old saved 1.09-1.23 (1.16, before joint-0 penalty) |
  row1 x5/3 1.10-1.25 (1.17) | row1 x2.5 1.14-1.30 (1.21) | row1 x3 1.15-1.31 (1.22). Plus ~+0.03 from a1 always saturated in mid turn (0.98 -> 1.00).
  Release needs ~1.2: expect 5 of 7 converted, the two most rotated doors (ep 5, 14; proxy >= 0.0725, ~6% of placements) borderline.
- Action-level check of the saved edit (run 67): only a1 changes materially (near approach .72->.83, mid turn .98->1.00, opening .19->.30, hold -.04->-.10);
  other commands change <0.03 on average in turn/opening/hold; sign flips ~0; gripper sign flips 1-2.5%.

## CURRENT BEST (saved run 68, /work/best_2): W2,b2 row 1 x 2.5 ; W0 columns joint_vel 4 and 6 x 0.65 with b0 correction. Nothing else.
   Old edit kept in /work/best_1 (rows 0-3 x1.539 + same wrist change) - superseded.
"""
with open('/work/notes.md', 'a') as f:
    f.write(notes)
print("notes updated; length", len(open('/work/notes.md').read()))
```