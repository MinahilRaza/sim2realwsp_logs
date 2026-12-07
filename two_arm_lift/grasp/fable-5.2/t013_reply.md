HYPOTHESIS: The policy uses robot0's finger velocity as its "still closing, do not lift" signal; in the target environment robot0's gripper slews at half rate, so the signal is half as strong, robot0's arm lifts before the fingers reach handle0 (missed or poor grasp), and the subsequent open/re-reach/re-close cycle is slow and fragile.

Seed 72 shows the mechanism directly: in training the close command saturates at step 34 with the fingers on the handle (gap 23.6 mm) and the lift command turns positive at the same step; in target at step 34 the command is only at -0.1 (gap 52 mm, fingers still closing) yet the lift command is already +24 mm/step, so robot0's hand rises 6 cm without the handle (handle 78 mm below the grip site), the fingers close on air (gap 2.7 mm), and the policy must re-open, descend and re-close, re-grasping only at step ~100. On that second attempt, with the arm at rest, the lift waited until the fingers stopped. Next I will run the per-episode counterfactual: for the episodes with a premature lift (seeds 72, 2, 56, 79, 7, 9) I print robot0's lift command at the recorded states with the finger-velocity inputs scaled ×1, ×2, ×3. If ×2 restores "wait" (negative command) during closing at the steps where the arm had not yet moved, that supports the edit; I also then look at why seed 72 fails at the end.

```python
def lift0_scaled(e, ts, s):
    O2=obs_tg[e,ts].copy(); O2[:,67:69]*=s
    return lift_from_out(raw_out(W,O2))[0]
for e in [17, 2, 14, 19, 7, 9]:
    f0=full0_tg[e]; ts=np.arange(max(f0-18,0), f0+3)
    print('seed',seeds[e],'full0',f0,'steps',ts[0],'..',ts[-1])
    print('  c0     ', c0_tg[e,ts].round(1))
    print('  qvel mm/s', (obs_tg[e,ts,67]*1000).round(0))
    print('  eefz mm ', ((obs_tg[e,ts,56]-obs_tg[e,ts,56].min())*1000).round(0))
    for s in (1,2,3):
        print(f'  lift0 x{s}', lift0_scaled(e,ts,s).round(0))
```