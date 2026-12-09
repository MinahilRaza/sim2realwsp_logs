HYPOTHESIS: cause (1) velocity-feedback instability (the policy's high-pass readout of joint/fingertip velocity across history frames + the SDK follower's extra high-frequency lag), fixed by low-passing the velocity readout; cause (2) weak static error feedback leaves 3–7 cm offsets (goal 0 unrecoverable)

Under the real-plant model, edit B lifts success from 0/20 to 15/20 on the target initial states (all 15 goal-1–3 cases) and from 8/50 to 48/50 on the training initial states with calm final speeds (no case above 0.2 m/s), the remaining failures being goal 0 (0.07 m offset, calm) and one case that settles far away (tr38, to be inspected). I save B now as the current best edit (W0 velocity columns averaged over the six history frames, DC gain preserved) and copy it to /work/best_1, then evaluate the alternatives A0.25 and C0.5 on the same set. Confirmation for the comparison: whether a pure gain reduction (A) matches B's real-plant success and whether it changes the final distances; a candidate that keeps success ≥ B's with equal or better margins is preferred.

```python
save_edit('W0', W0_B.astype(load_original('W0').dtype))
import shutil, os
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited', '/work/best_1')
print("saved edit B; edited tensors:", edited(), " files:", os.listdir('/work/best_1'))
# sanity: averaged columns differ from original only in velocity columns
dW = load('W0') - load_original('W0'); changed = np.where(np.abs(dW).sum(0) > 0)[0]
print("changed columns:", len(changed), "all velocity columns:", set(changed) == set(sum(qd_cols,[]) + sum(tv_cols,[])))
open('/work/notes.md','a').write("""
## Run 40: batched real-plant surrogate, 20 target + 50 train inits (latency 1)
- orig: target 0/20, train 8/50 (spd ~1 m/s). B: target 15/20 (all g1-3), train 48/50, spd 0.00; failures = goal 0 (d .07) + tr0 (g0) + tr38 (d .235).
- SAVED edit B (W0: each qd (7x6 frames) and tip_vel (3x6) channel's 6 frame weights replaced by their mean) -> /work/edited and /work/best_1
""")
t0=time.time()
res_A = run_batch(cands['A0.25'], inits_eval, plant='real', latency=1); s_A = report('A0.25', res_A)
res_C = run_batch(cands['C0.5'], inits_eval, plant='real', latency=1); s_C = report('C0.5', res_C)
print("time %.0fs" % (time.time()-t0))
print("A0.25 failures:", [labels_eval[i] + f"(d={res_A['dist'][-50:,i].mean():.3f})" for i in np.where(~s_A)[0]])
print("C0.5 failures:", [labels_eval[i] + f"(d={res_C['dist'][-50:,i].mean():.3f})" for i in np.where(~s_C)[0]])
print("recorded training success of tr38:", tr['success'][38], " final d recorded:", np.linalg.norm(tr['obs'][38,399,OBS_FIELDS['hist5_err5']])/5)
```