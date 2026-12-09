HYPOTHESIS: the failures have two causes: (1) a velocity-feedback instability — the policy's high-pass readout of joint/fingertip velocity over the history frames, combined with the SDK follower's extra high-frequency lag, produces the 4.6 Hz limit cycle (confirmed in the surrogate: original 0/12 stable, low-passed or down-scaled velocity readout 12/12, and also fully stable in the sim control); (2) a steady-state offset of 0.03–0.07 m that the policy has with the body frozen (goal 0 fails for this reason even in training)

Both edit families work in the surrogate: scaling the velocity input columns to 0.25 (A0.25), averaging each velocity channel over its six frames (B) or both (C0.5) stabilize all 12 real-plant cases and all 13 sim cases, with the same steady-state distances as the original policy. I record this in the notes and then investigate cause (2): the direction and size of the residual fingertip error at the end of the training and target rollouts (per goal, in the base frame), which tells whether the offset is a systematic bias (e.g. always short in x or low in z) that a targeted edit could remove, and how close goals 1–3 sit to the 0.05 m threshold. Confirmation of a systematic bias: final error vectors clustered in one direction across goals; a goal-dependent scatter would instead point to the policy's limited precision near the goal.

```python
open('/work/notes.md','a').write("""
## Mechanism (runs 17-33)
- Real plant identified: joints follow SENT command (ref predicted +0.2s, 10 Hz) with ~1-step latency as a 0.2 s re-planned cubic
  (step test fit: t10/50/90 = .07/.13/.19 vs meas .07/.13/.20). Open-loop replay R2 .975-.997, osc amplitude ratio .8-1.1.
- Sim plant: filtered_goal delayed 2 steps -> ref gen (replica exact) -> PD joints 2nd-order (fit wn 20-80, zeta .4-1.7).
- Linear decomposition of recorded action oscillation (R2 .95-1.0): driven by qd (share .5), tip_vel (.3), action history (.2); positions/err ~0.
- Policy reads velocity with high-pass pattern across frames (newest frame dominant, sign-alternating): wr1 |G|=.094 @4.6Hz vs DC .039;
  el0 tipv_z .195 vs DC .105. Positive DC qd->a gain for sh0..wr0 (lead); negative for wr1.
- Surrogate closed loop (run_loop2): real plant orig 0/12 success (spd ~1 m/s), sim control orig 9/13 (pessimistic; recorded 13/13).
- EDITS on W0 velocity columns (qd all 7 joints x 6 frames, tip_vel 3 x 6 frames):
  A alpha=0.5: real 8/12 ; A alpha=0.25: real 12/12, sim 13/13 ; B (average over frames, DC kept): real 12/12 sim 13/13 ; C (B + 0.5): same.
  Final distances unchanged (real .041, sim .027).
## Open: goal 0 (1.25,0,0.85) steady-state offset ~0.07 m in both envs; goals 2-3 settle at .042-.048 (marginal).
""")
print("Final fingertip error vector (goal - tip, base frame, metres) averaged over the last 50 steps")
print("TRAINING (rollouts 0-3 = target goals, then others):")
for e in list(range(4)) + list(range(4,100,6)):
    L=tr['length'][e]; ev = tr['obs'][e,L-50:L,OBS_FIELDS['hist5_err5']].mean(0)/5
    print(f"r{e:2d} g{tr['goal_id'][e]:+d} goal_b {np.round(tr['obs'][e,0,OBS_FIELDS['hist5_target_b']],2)} succ {int(tr['success'][e])} err {np.round(ev,3)} |e|={np.linalg.norm(ev):.3f}")
print("TARGET:")
for e in range(0,20):
    L=tg['length'][e]; ev = tg['obs'][e,L-50:L,OBS_FIELDS['hist5_err5']].mean(0)/5
    print(f"r{e:2d} g{tg['goal_id'][e]} err {np.round(ev,3)} |e|={np.linalg.norm(ev):.3f}")
# summary over all training rollouts: mean err vector and mean |e|
E = np.array([tr['obs'][e,tr['length'][e]-50:tr['length'][e],OBS_FIELDS['hist5_err5']].mean(0)/5 for e in range(100)])
print("train mean final err vec:", E.mean(0).round(4), " mean |e|:", np.linalg.norm(E,axis=1).mean().round(3), " frac |e|>0.04:", (np.linalg.norm(E,axis=1)>0.04).mean())
```