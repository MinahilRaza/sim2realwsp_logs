HYPOTHESIS: The target carton is a scaled-down carton (origin rests 1.9 cm lower, top about 3.8 cm lower, narrower) and the policy closes its gripper where it learned to for the tall carton; but the closing decision is evidently not keyed to hand height (a ±7 cm consistent vertical displacement changes the close fraction only from 0.33 to 0.57), so it must be triggered by other inputs — possibly horizontal alignment, velocities or finger state — which I still have to identify.

The height profile surprised me: with the hand displaced vertically by up to 7 cm in a fully consistent way, the gripper command and the commanded descent barely change in either environment. So the "close now" decision is not a height threshold. To find which inputs carry the decision, I will do input-group patching within each episode: take a state 4 steps before the first closing (A) and one 1-2 steps after (B), and swap one input group at a time between A and B to see which group moves the gripper output from open to close. The groups that flip the output are the trigger pathway.

```python
groups = dict(OBS_FIELDS)
def patch_test(obs, fc, offA=-4, offB=1, mask=None):
    es = [e for e in range(obs.shape[0]) if fc[e] + offA > 5 and (mask is None or mask[e])]
    A = np.array([obs[e, fc[e] + offA] for e in es]); B = np.array([obs[e, fc[e] + offB] for e in es])
    oA = raw_out(W, A)[:, 7]; oB = raw_out(W, B)[:, 7]
    print(f'  base: A grip {oA.mean():+.2f} (frac close {(oA > 0).mean():.2f}), B grip {oB.mean():+.2f} (frac close {(oB > 0).mean():.2f}), n={len(es)}')
    for g, sl in groups.items():
        A2 = A.copy(); A2[:, sl] = B[:, sl]; B2 = B.copy(); B2[:, sl] = A[:, sl]
        a2 = raw_out(W, A2)[:, 7]; b2 = raw_out(W, B2)[:, 7]
        print(f'   {g:18s} A<-B: {a2.mean():+.2f} (d {a2.mean() - oA.mean():+.2f}, close {(a2 > 0).mean():.2f}) | B<-A: {b2.mean():+.2f} (d {b2.mean() - oB.mean():+.2f}, close {(b2 > 0).mean():.2f})')
print('TRAIN'); patch_test(obs_tr, fc_tr)
print('TARGET'); patch_test(obs_tg, fc_tg)
# look at raw gripper output time course around first close for a few episodes
for e in [0, 1, 2]:
    t0 = fc_tr[e]
    o = raw_out(W, obs_tr[e, t0 - 8:t0 + 6])
    print('train ep', e, 'grip raw around close:', o[:, 7].round(2))
    print('    joint_vel[1,3,5]:', obs_tr[e, t0 - 8:t0 + 6][:, [36, 38, 40]].round(2).T.tolist())
```