HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed. The fingers therefore reach the handle bar about 4-6 steps later than in training while the arm lift stays on schedule. The gated anticipation edit (F1g.30) restores contact timing without touching the hold or the arms.

The comparison table supports the saved edit. F1g.30 and the constant-bias F1 give the same contact timing in the target model (median 0; 62% vs 58% within ±2 steps). But the gate suppresses far fewer retry-open commands (1.5% of retry states vs 4.8%) and is slightly less early with the training gripper. best_3 and the speed-gated C2 over-anticipate: median −2, 22-25% of episodes more than 5 steps early, 9-12% high closes. The perception fix F2 (finger velocity ×1.9) does not move gripper timing at all (+4, like the original) and changes arm actions strongly (99th percentile 0.85), so it stays rejected. All a7-only edits leave the arm and robot1 outputs exactly unchanged and flip no hold-phase commands. I am confident the fix addresses the cause, but the predicted gain in target success is modest (a few points), with real uncertainty from the closed-loop effects I cannot simulate. I will record the final table and decision in the notes and then finish.

```python
with open('/work/notes.md','a') as fh:
    fh.write("""
## Runs 105-108 FINAL (submitted: F1g.30 = /work/edited = /work/best_4)
- Edit: W2[7,31] -= 0.0802, W2[7,202] -= 0.0802, b2[7] += 0.1566 (offset 0.30 at median pre-onset approach state, 0 at hold median). Only a7 (robot0 gripper) changes.
- Gripper-speed robustness (contact-lag median, target model): r=.09 +3 | .111 0 | .13 -1 | .15 -2 (best3: +1/-2/-3/-5).
- Replay check: real fingers ~1 step slower than ramp model in both envs => true target lag of F1g.30 ~ +1 (slightly late, safe side); orig ~ +5 (real +5..+6).
- Final table (contact lag median / within+-2 / <-5 ; high closes ; train-gripper lag median / high ; retry->close ; arm change p99):
  orig +4/.13/.06 ; .03 ; -2/.04 ; 0 ; 0 | F1 const .30: 0/.58/.15 ; .07 ; -6/.25 ; .048 ; 0 | F1g.30: 0/.62/.14 ; .07 ; -5/.23 ; .015 ; 0
  best3 -2/.47/.25 ; .12 ; -8/.34 ; .021 ; 0 | C2 -2/.42/.22 ; .09 ; -7/.30 ; .048 ; 0 | F2 vel x1.9: +4/.13/.05 ; .03 ; -2/.08 ; .003 ; 0.85 (arms perturbed, timing unchanged)
- Expect: target success modestly up (orig ~87%; env-caused robot0 failures ~7-9 pts addressable; added early-close risk ~+4 pts high closes) -> net + few pts, uncertain. Train env reported score likely lower (early closes).
""")
print(open('/work/notes.md').read()[-1500:])
print(edited(), np.abs(load('W2')-np.load('/work/best_4/W2.npy')).max(), np.abs(load('b2')-np.load('/work/best_4/b2.npy')).max())
```