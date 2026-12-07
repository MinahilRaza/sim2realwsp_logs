HYPOTHESIS: The target environment makes the arm about 0.71x as fast (softer joint controller) and delays every action by two control steps; the policy keeps the gripper open during the approach only while it reads a high joint speed, so the slower arm lets the built-in "brake the opening / start closing" behaviour fire from the first steps, and the dead time then sustains a finger oscillation; reading the joint speed at its training-equivalent scale should remove the trigger.

The per-step view corrects my earlier relay picture of the approach. In training the gripper command is near zero only for a few steps at the end of the initial opening (steps 4-12) and then goes clearly negative (-0.5 to -1.2) for the rest of the approach, with the fingers resting at 0.039-0.040. In the target the recorded command keeps crossing zero (36-65% positive in the first 25 steps) and the fingers swing between about 0.025 and 0.037 from step 6 onward; with joint velocity divided by 0.71 the command on those same recorded states is negative almost throughout (0-9% positive after step 8), even in the moments where the recorded command had turned positive. So the speed reading is what keeps the oscillation alive, not only what starts it. The remaining design question for this edit is whether joint acceleration should be rescaled as well: a halved stiffness with critical damping is exactly the training arm slowed in time by a factor 0.71, which would scale velocities by 0.71 and accelerations by 0.5. I will check this on the data by comparing the velocity-acceleration relation during the first acceleration from rest (same saturated commands in both environments) and during steady transit, with and without rescaling, and look at how training and target distributions of the acceleration inputs compare.

```python
# 1. start-of-motion transient: joints commanded at saturation from step 0. Train: motion starts step 0; target: step 2.
def start_transient(obs, act, j, shift, n=9):
    V, A = [], []
    for e in range(obs.shape[0]):
        a = act[e, :n + 2, j]
        if np.all(np.abs(a[:6]) > 0.999) and np.all(np.sign(a[:6]) == np.sign(a[0])):
            s = np.sign(a[0])
            V.append(s * obs[e, shift:shift + n, JV][:, j]); A.append(s * obs[e, shift:shift + n, JA][:, j])
    return np.array(V), np.array(A)
for j in (1, 3):
    Vt, At = start_transient(obs_tr, act_tr, j, 0); Vg, Ag = start_transient(obs_tg, act_tg, j, 2)
    print(f'joint {j}: episodes with saturated start: train {len(Vt)}, target {len(Vg)}')
    print('   train  vel :', np.round(np.median(Vt, 0), 3)); print('   train  acc :', np.round(np.median(At, 0), 2))
    print('   target vel :', np.round(np.median(Vg, 0), 3)); print('   target acc :', np.round(np.median(Ag, 0), 2))
    print('   target vel/0.71 :', np.round(np.median(Vg, 0) / 0.71, 3)); print('   target acc/0.5  :', np.round(np.median(Ag, 0) / 0.5, 2))

# 2. distribution of acceleration inputs (normalised) in the two environments, approach window
for name, o in (('train', obs_tr[:, 10:60]), ('target', obs_tg[:, 10:60])):
    xa = normalize(o.reshape(-1, 64))[:, JA]; xv = normalize(o.reshape(-1, 64))[:, JV]
    print(f'{name}: normalised joint_acc std per joint {np.round(xa.std(0), 2)}  | 95th pct |x| {np.round(np.percentile(np.abs(xa), 95, axis=0), 2)}')
    print(f'{name}: normalised joint_vel 95th pct |x| {np.round(np.percentile(np.abs(xv), 95, axis=0), 2)}')

# 3. effect of acc rescaling on the gripper cue and on arm actions for matched approach states (same pairs as before)
def rep(name, O):
    o = policy_forward(W, O)[5]
    print(f'  {name:28s} a7 med {np.median(o[:, 7]):+.2f} frac>0 {(o[:, 7] > 0).mean():.2f} | arm |clip diff to train| {np.abs(np.clip(o[:, :7], -1, 1) - np.clip(out_tr[:, :7], -1, 1)).mean():.3f} | arm pre-clip corr with train {np.corrcoef(o[:, :7].ravel(), out_tr[:, :7].ravel())[0,1]:.3f}')
print('\nmatched approach states (505 pairs):')
rep('target as is', O_tg)
for cv, ca in ((0.71, None), (0.71, 0.71), (0.71, 0.5), (0.65, None), (0.78, None), (1.0, 0.5)):
    rep(f'vel/{cv}' + (f', acc/{ca}' if ca else ''), Xread(O_tg, cv, ca))
```