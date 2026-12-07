HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower, narrower); the policy's grasp is a timed, velocity-coded macro started by horizontal alignment with almost no height feedback (±2 cm of hand height changes the gripper output by only about ±0.1 at every step of the macro), so the fingers close around the height suited to the tall carton and on the short carton catch its gable or nothing; success then depends on the chance phase of the reopen/reclose chatter while the hand keeps descending.

Inside the macro the height sensitivity is uniformly weak, while the gripper output swings by more than 1 from step to step, driven by velocities. So there is no moment at which height decides. What matters now is the feedback that distinguishes "caught the carton" from "closed on nothing": in target seed 0 the policy reopened at step 79 and kept descending, in the matching training episode it clamped and lifted. I will patch input groups between these matched states (same seed, same time, different outcome) across all matched pairs at a few steps after the first close, to see which inputs make the policy clamp-and-lift versus reopen-and-descend. That tells me what a fix must preserve and what it can use.

```python
# matched pairs: target state vs train state at same seed, k steps after own first close; compare gripper & a1
def matched_patch(k, cond=None):
    A, B = [], []
    for i, s in enumerate(seeds):
        ta, tb = fc_tg[i] + k, fc_tr[s] + k
        A.append(obs_tg[i, ta]); B.append(obs_tr[s, tb])
    A, B = np.array(A), np.array(B)
    oA, oB = raw_out(W, A), raw_out(W, B)
    print(f'k={k}: target grip {oA[:, 7].mean():+.2f} (close {np.mean(oA[:, 7] > 0):.2f}) a1 {np.clip(oA[:, 1], -1, 1).mean():+.2f} a3 {np.clip(oA[:, 3], -1, 1).mean():+.2f} | train grip {oB[:, 7].mean():+.2f} (close {np.mean(oB[:, 7] > 0):.2f}) a1 {np.clip(oB[:, 1], -1, 1).mean():+.2f} a3 {np.clip(oB[:, 3], -1, 1).mean():+.2f}')
    print(f'     target q0 {A[:, 60].mean():.3f} qvel0 {A[:, 62].mean():+.3f} tilt {tilt(A[:, 10:14]).mean():.1f} | train q0 {B[:, 60].mean():.3f} qvel0 {B[:, 62].mean():+.3f} tilt {tilt(B[:, 10:14]).mean():.1f}')
    for g, sl in groups.items():
        A2 = A.copy(); A2[:, sl] = B[:, sl]
        a2 = raw_out(W, A2)
        d = (a2 - oA)[:, [1, 3, 7]].mean(0)
        if np.abs(d).max() > 0.15:
            print(f'       target<-train {g:18s}: d a1 {d[0]:+.2f} d a3 {d[1]:+.2f} d grip {d[2]:+.2f}')
for k in [4, 6, 8, 10, 12, 14]:
    matched_patch(k)
```