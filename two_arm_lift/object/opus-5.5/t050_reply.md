HYPOTHESIS: The target pot is ~20% larger (wall/rim 1.4 cm further out, 2.8 cm higher). The policy's training absolute approach path reaches rim height ~3 cm too far inward relative to the bar, so it jams on the rim and never closes, and its hold height is marginal.

The surrogate tracks the recorded eef trajectories to only ~1-2 cm median by t=10-20, worse for robot0 and in the target. That is not yet good enough to compare edits at the 1-2 cm level. I need to know whether the error comes from the kinematic/dynamic model or from closed-loop divergence (policy sensitivity to small observation mismatches, e.g. gripper qpos, joint_acc, quat). So I will check three things:
- (a) whether the policy exactly reproduces the recorded actions from the recorded observations,
- (b) the open-loop replay error with recorded actions,
- (c) which observation fields the surrogate gets wrong at step 1 to 5.

If open-loop replay is accurate (<0.3 cm), the model is fine and any remaining divergence is inherent closed-loop sensitivity. I would then evaluate edits by the shift of the ensemble statistics rather than per-episode paths.

```python
# (a) policy reproduces recorded actions?
a_pred = np.asarray(policy_act(Wo, Otr[:5, :50].reshape(-1,119)))
print("max |policy - recorded| train:", np.abs(a_pred - Atr[:5, :50].reshape(-1,16)).max().round(5))
a_pred = np.asarray(policy_act(Wo, Otg[:5, :50].reshape(-1,119)))
print("max |policy - recorded| target:", np.abs(a_pred - Atg[:5, :50].reshape(-1,16)).max().round(5))
# (b) open-loop replay with recorded actions
def replay(Orec, Arec, T=30):
    n = len(Orec); res = {}
    for r in (0,1):
        q = Orec[:, 0, cs[r][0]].copy(); v = Orec[:, 0, sl('robot%d_joint_vel'%r)].copy(); P = []
        for t in range(T):
            u = 0.05*Arec[:, t, 8*r:8*r+7]
            q, v = q + Ad[0,1]*v + Bd[0,0]*u, Ad[1,1]*v + Bd[1,0]*u
            P.append(fk(q, r)[0])
        res[r] = np.stack(P,1)
    return res
for name, Orec, Arec in [('TRAIN', Otr, Atr), ('TARGET', Otg, Atg)]:
    P = replay(Orec, Arec)
    for r in (0,1):
        err = np.linalg.norm(P[r] - Orec[:, 1:31, cs[r][3]], axis=-1)*100
        print(name, "open-loop replay robot", r, "median err cm t=5,10,15,20,25,30:", np.round(np.median(err[:, [4,9,14,19,24,29]],0),2), "90pct", np.round(np.percentile(err[:, [4,9,14,19,24,29]],90,0),2))
# (c) field-wise surrogate errors at steps 1..5 (normalized units), training
TR, _ = surrogate(Wo, Otr[:, 0], T=6)
xs = normalize(TR[:, 1:6].reshape(-1,119)); xr = normalize(Otr[:, 1:6].reshape(-1,119))
e = np.abs(xs - xr).mean(0)
fe = {k: e[v].max().round(3) for k, v in F.items()}
print("max normalized abs err per field (steps1-5):", fe)
```