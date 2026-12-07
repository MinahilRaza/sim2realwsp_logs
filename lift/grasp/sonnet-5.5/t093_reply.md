HYPOTHESIS: In the target, the contact kick when the open fingers touch the cube makes the policy start closing while the gripper is still too high on the cube (gz below about -1 cm), and a high pinch slips more in the target; delaying the close until the eef is low enough on the cube addresses this.

Run 91 rejected the input-shrinking idea: scaling joint_vel/joint_acc weights cuts the target-versus-train action difference only about as much as it distorts the policy on training states (for example acc x0.5: fidelity error 0.128 on a7 for an invariance gain of 0.05). The policy genuinely relies on those inputs. The remaining lever is the close decision itself. I will measure, for all train (100) and target (20) episodes, the eef-to-cube height gz at the first step where a7>0.3 with the fingers still open (fs>70 mm), the outcome, and whether the arm keeps descending after that step (eef dz over the next 6 steps). I need this to choose a close-height threshold with evidence and to check that the arm's own action keeps descending when the close is held back; that is a precondition for a gate on a7 alone to work. Outcome rates by gz bin, separately in train and in the target, will show whether a tighter threshold (about -1 cm) is justified.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
F = OBS_FIELDS
gq = F['gripper_qpos']; ep_i = F['eef_pos']
def onset_info(O, A, S):
    rows = []
    for e in range(O.shape[0]):
        fs = (O[e, :, gq][:, 0] - O[e, :, gq][:, 1]) * 1000
        idx = np.where((A[e, :, 7] > 0.3) & (fs > 70))[0]
        idx = idx[idx >= 60]
        if len(idx) == 0:
            rows.append((e, -1, np.nan, np.nan, np.nan, S[e])); continue
        t = idx[0]
        gz = O[e, t, 9] * 100
        dz = (O[e, min(t+6, 499), ep_i][2] - O[e, t, ep_i][2]) * 100
        rows.append((e, t, gz, dz, fs[t], S[e]))
    return np.array(rows, dtype=float)
R_tr = onset_info(TR_O, TR_A, TR_S); R_tg = onset_info(TG_O, TG_A, TG_S)
bins = [-100, -3, -2, -1.5, -1.0, -0.5, 0, 100]
for name, R in (("TRAIN", R_tr), ("TARGET", R_tg)):
    ok = ~np.isnan(R[:, 2])
    print(name, "episodes with onset found:", ok.sum(), "of", len(R))
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = ok & (R[:, 2] >= lo) & (R[:, 2] < hi)
        if m.sum():
            print(f"  gz in [{lo:5.1f},{hi:5.1f}) n={m.sum():3d} success={R[m,5].mean():.2f} eef dz next6 (cm)={np.nanmean(R[m,3]):+.2f}")
print("target per-episode (e, t_close, gz, dz6, fs, success):")
for r in R_tg: print(np.round(r, 2))
# arm vertical intent: eef dz at next 6 steps for train onsets with gz<-1
m = (~np.isnan(R_tr[:, 2])) & (R_tr[:, 2] < -1.0)
print("train onsets with gz<-1:", m.sum(), " eef dz next6 mean", np.nanmean(R_tr[m, 3]), " frac still descending (dz<-0.3cm):", np.mean(R_tr[m, 3] < -0.3))
```