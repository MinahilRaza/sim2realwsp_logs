HYPOTHESIS: the target's handle-position observation carries a fixed world-frame +1.0 cm x bias plus ~3 mm i.i.d. noise; the bias moves the finger-opening point 1 cm toward the lever tip so the door-side finger hits the tip; subtracting the bias at the network input (b0 shift on channels 3 and 10) restores the training behaviour.

The comparison shows that the decision-only alternative C (cancelling the bias in the ten strongest "open" units via b1) is ineffective (a7 at the target opening states −0.05 vs the intended +0.12; residual deviation from the intended actions 0.12–0.17 on a3/a7, barely better than the original's 0.15–0.18), because the handle reading enters 119 of the 256 second-layer units; only the input-level correction (A) restores the intended actions exactly, and B (A plus a 0.3 cm safety margin) deviates from them by only 0.02–0.06. Before fixing the final choice between A and B, I verify the noise model that the margin argument relies on: distribution shape, per-axis std, and temporal autocorrelation of the handle-offset residual in the pre-contact phase (i.i.d. Gaussian noise supports the ~2.8 mm opening-point scatter estimate; correlated noise would make it larger and would favour the margin).

```python
# residual of target handle offset around its per-episode pre-contact mean (first 30 steps, handle untouched)
resid = (off_tg[:,:30] - off_tg[:,:30].mean(axis=1, keepdims=True)).reshape(-1,3)
print("noise std per axis (m):", resid.std(0).round(4))
from scipy import stats
print("normality (Shapiro p) per axis:", [round(stats.shapiro(resid[:,i]).pvalue,3) for i in range(3)], " kurtosis:", stats.kurtosis(resid,axis=0).round(2))
# lag-1 autocorrelation within episodes
r = off_tg[:,:30] - off_tg[:,:30].mean(axis=1, keepdims=True)
ac1 = np.mean([np.corrcoef(r[e,:-1,i], r[e,1:,i])[0,1] for e in range(20) for i in range(3)])
print("mean lag-1 autocorrelation:", ac1.round(3))
# cross-correlation between axes
print("axis correlation matrix:\n", np.corrcoef(resid.T).round(2))
# write notes
notes = """# Notes (door policy repair)
## Diagnosis
- Target env differs ONLY in the handle position observation (channels 3-5 handle_pos and 10-12 handle_to_eef_pos, same noise realisation):
  * constant bias +0.0100 m (+-0.0005 across 20 eps) in WORLD x, constant over the episode, uncorrelated with door yaw (slope -3e-5) -> sensor offset, not geometry
  * i.i.d. Gaussian-like noise sigma ~3 mm per axis per step (second-difference std 0.007 vs <=0.0007 for all other channels)
- Mechanism: policy approaches lever tip diagonally with fingers closed, opens fingers when eef is ~2.9 cm beyond the tip (-x, door frame), then slides +x so the bar enters between fingers (finger axis ~ world y), presses down, pulls.
  Train: clearance dx = -0.0294 +- 0.0034 (all dx<-0.024 grasp ok; dx=-0.0206,-0.0178 failed). Target: dx = -0.0188 +- 0.0061; all 8 failed/delayed eps have dx >= -0.016, successes dx <= -0.0175.
  Bias -> door-side finger hits lever tip -> gripper jams (finger qpos 0.000/-0.026), policy repeats same action for 400 steps.
- Target success 14/20 vs 19/20 matched training eps. Action sensitivity on clean obs: bias RMS 0.05-0.19 (a3,a7 largest), noise 0.013-0.048.
## Edits
- A: b0 += W0 @ (shift/std), shift = -0.010 on raw channels 3 and 10 (exact input-offset compensation). Check: edited(biased obs)==original(clean obs) to 1e-7. At target opening states of failing eps: a7 -0.10 -> +0.12 (keep closed), a0 -0.15 -> -0.24, a3 +0.23 -> -0.05 (continue approach). Deviation on clean train obs RMS 0.02-0.2.
- B: same with shift -0.013 (1.0 cm bias + 0.3 cm margin ~ 1 sigma of noise-induced opening-point scatter 2.8 mm). Larger clearance never failed in training (up to 3.8 cm) but is slower (t_turn 88 vs 75).
- C (rejected): b1 shift on top-10 'open' h1 units: ineffective (a7 -0.05 vs intended +0.12); decision distributed over ~119 units.
## Status: candidate A saved in /work/edited (b0). Deciding A vs B.
"""
open('/work/notes.md','w').write(notes); print("notes written")
```