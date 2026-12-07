HYPOTHESIS: The only target difference is the corrupted carton-position observation (constant world bias b ≈ (+1.49, +1.50, 0) cm plus about 3 mm white noise, in milk_pos and, rotated by the gripper orientation, in milk_to_eef_pos). The bias, not the noise, drives the failures. Edit B fixes it at the input where it enters.

Edit B degrades gracefully when conditions differ from what I measured:

| Variation of the real bias | Residual pre-grasp error, B (uncorrected 0.095) |
|---|---|
| ±20% magnitude | 0.016-0.023 |
| rotated ±20° | 0.029 (about a third, matching the 0.7 cm vector mismatch) |
| extra 3 mm in z | 0.006 |

It is insensitive to the Taylor expansion point (0.002 change between grasp-onset and mean-pre-grasp orientations), and every training episode is restored (worst per-episode residual 0.013). In the clean training environment, edits A and B shift actions as a −b bias would (B: 0.095), so the reported training score will probably fall. That is inherent to any fix: the bias is consistent across both carton-position fields and cannot be detected from one observation. To confirm the mechanism in Cartesian terms, I'll translate action differences into predicted gripper motion. A linear map from actions and joint velocities to the next-step grip-site displacement, fitted on near-grasp training steps (a data model, not a weight fit), lets me check two things. The unedited policy under the bias should push the gripper along +b, toward the phantom carton. Edit B should cancel that push.

```python
# local linear model: d_eef[t] = eef[t+1]-eef[t] ~ a[t,:7], joint_vel[t]  on near-grasp train steps
Xs=[];Ys=[];idxs=[]
for e in range(100):
    for t in np.where(near[e])[0]:
        if t+1<500:
            Xs.append(np.concatenate([Atr[e,t,:7], Otr[e,t,F['joint_vel']]])); Ys.append(Otr[e,t+1,F['eef_pos']]-Otr[e,t,F['eef_pos']]); idxs.append((e,t))
Xs=np.array(Xs); Ys=np.array(Ys)
lm = LinearRegression().fit(Xs,Ys)
print('R2 of eef-step model', lm.score(Xs,Ys).round(3))
ee = np.array([i[0] for i in idxs]); tt = np.array([i[1] for i in idxs])
G = lm.coef_[:, :7]  # eef displacement per unit action (approx, near grasp)
for nm, Wd in [('orig',W_orig),('A const',WA),('B linear',WB)]:
    Ap = act(Wd, Opert)[ee,tt,:7]
    dv = (Ap - A0[ee,tt,:7])@G.T   # predicted extra eef step (m) due to bias
    print(nm, 'mean extra eef step per control step (mm):', (dv.mean(0)*1000).round(3), ' cos with b:', (dv.mean(0)@bvec/np.linalg.norm(dv.mean(0))/np.linalg.norm(bvec)).round(3))
```