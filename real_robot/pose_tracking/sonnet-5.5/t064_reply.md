HYPOTHESIS: The failure is a limit cycle from the policy's instantaneous velocity feedback meeting about 50 ms of extra arm lag; the smaller remaining misses are static aiming errors with the body frozen.

The offline checks on recorded data behave as predicted. On the oscillating target steps the edited network's action ripple falls by 40-75% per arm joint, and commanded fingertip ripple from 8.0 to 3.1 cm rms, even before the closed loop calms the velocities. The velocity edit changes resting actions by exactly zero. On settled steps the commanded tip moves down by 2-3 cm for mid and far goals, and during approach the motion direction is largely unchanged (median cosine 0.97, 12% larger). One thing did not go as predicted: the immediate x shift for far goals is slightly backward (about 0.4 cm), not forward, so the forward benefit comes through the closed loop, which only the surrogate shows. I will now save W0 and b0, verify the saved weights, back them up, and write the notes.

```python
W0_new = FINAL['W0'].astype(np.float32); b0_new = FINAL['b0'].astype(np.float32)
print('shapes', W0_new.shape, b0_new.shape, np.abs(W0_new-load_original('W0')).max(), np.abs(b0_new-load_original('b0')).max())
save_edit('W0', W0_new); save_edit('b0', b0_new)
print(edited())
cur = {k:v.astype(np.float64) for k,v in current_weights().items()}
changed_cols = np.where(np.abs(cur['W0']-W0orig['W0']).max(0)>0)[0]
print('changed W0 columns:', len(changed_cols), 'untouched groups: act_hist', not np.any(changed_cols>=150), 'arm_q', not np.any(np.isin(changed_cols, cols_of('q'))), 'base', not np.any(changed_cols<12))
ev(cur,'SAVED')
S,C,Dm=chain_eval(cur,'tg',goals_seq,starts); S2,C2,_=chain_eval(cur,'trn',goals_seq,starts)
print('saved: new-goal chains target-surr', S.sum(), '/150 train-surr', S2.sum(), '/150')
import shutil, os
shutil.copytree('/work/edited','/work/best_1', dirs_exist_ok=True)
notes = '''# Notes (Spot arm weight repair)
## Diagnosis (code runs 1-36)
- Target = real arm: commands sent every 5th loop step (~109 ms) as 0.2 s SDK joint trajectory toward reference predicted 0.2 s ahead;
  loop 29 ms on send steps / 20 ms others. About 50 ms more action->joint lag than training around 4 Hz.
- All 20 target rollouts: 4.2 Hz limit cycle (late speed 0.2-0.37 m/s); mean errors same as training. No obs bias.
- Ripple inside policy comes from arm_qd and tip_vel inputs (counterfactuals, run 13).
## Offline models (data fits, no physics sim): train surrogate (ARX joints) 93/100 vs recorded 94;
  target surrogate (ARX or per-joint cubic model) 0/20, 4.4 Hz, over-rings goals 0/1 (pessimistic).
## Edits tried (runs 37-60): works: vel columns x0..0.25; vel mean over 6 frames; fails: velocity prediction, act-hist averaging,
  only qd or only tipv, body-action history set to nominal. err gain >=1.4 gives gross failures; 1.3 safe.
## SAVED (best_1): W0,b0 = vel(qd,tipv) mean over 6 hist frames then x0.5; err5 cols x1.3;
  virtual goal z' = z - 0.03*x_goal; x' = x + 0.02*(x-0.8)  (all input-column edits). Code run 62.
'''
open('/work/notes.md','w').write(notes)
```