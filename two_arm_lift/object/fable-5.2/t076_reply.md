HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls (pressing harder than it would in training, because its shoulder command also depends on absolute height); at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 75's audit is as expected for training: only the two shoulder channels change, strongly in the first 12 steps (mean -0.94 and -0.49) and by about 0.21 rms afterwards, with other joints and grippers changing by 0.05 or less. For the 20 recorded target seeds the contact model predicts both arms entering in 9 of the 10 recorded failures and 8 of the 10 recorded successes (the two exceptions are seeds 22 and 26, where the original itself only grasped after step 370). The audit also shows that in the target B changes the other joints by about 0.4 rms and flips the gripper sign in up to 12% of approach steps. Run 68 had B differing from the exact re-reading by 0.26 to 0.62 rms over all 16 outputs, not much smaller than the effect itself (0.34 to 0.90). So B's fixed joint offset is only a rough stand-in for the posture-dependent inverse-kinematics shift. This run measures that directly: the true joint shift for a 2.8 cm lowering at the home, touchdown, grasp and hold postures against the stored constant, and how much of the B-versus-exact output gap disappears when the constant is replaced by the mean shift of each phase. If one constant close to the grasp and hold shift cuts the gap substantially, I will rebuild B with it; if the gap is dominated by something else, I leave B as it is.

```python
print('stored reference: QREF r0', np.round(QREF[0], 3), '| DQ_REF r0', np.round(DQ_REF[0], 4)); print('                  QREF r1', np.round(QREF[1], 3), '| DQ_REF r1', np.round(DQ_REF[1], 4))
def true_dq(X, r, dz=-0.028):
    q = X[:, F[f'robot{r}_joint_pos']].astype(float)
    return ik_shift(q, r, np.broadcast_to(np.array([0, 0, dz]), (len(q), 3))) - q
rng = np.random.default_rng(3)
def sub(X, n=400): return X[rng.choice(len(X), min(n, len(X)), replace=False)]
phase_sets = {'home t0-2': obs_tg[:, :3].reshape(-1, 119), 'approach t3-12': obs_tg[:, 3:13].reshape(-1, 119), 'near handle (|z|<8mm, r0)': sub(obs_tg[np.abs(z0_) < 0.008]),
              'grasp on table': obs_tg[M_tg['grasp']], 'lift': sub(obs_tg[M_tg['lift']]), 'hold': sub(obs_tg[M_tg['hold']])}
DQ_PH = {}
for lab, X in phase_sets.items():
    d0 = true_dq(X, 0); d1 = true_dq(X, 1); DQ_PH[lab] = (d0.mean(0), d1.mean(0))
    print(f'{lab:28s} true dq r0 mean {np.round(d0.mean(0), 4)} sd {np.round(d0.std(0), 4)}')
    print(f'{"":28s} true dq r1 mean {np.round(d1.mean(0), 4)} sd {np.round(d1.std(0), 4)}')
    print(f'{"":28s} |mean - DQ_REF| r0 {np.round(np.abs(d0.mean(0) - DQ_REF[0]), 4)} r1 {np.round(np.abs(d1.mean(0) - DQ_REF[1]), 4)}')
# which part of the B-vs-exact gap is the joint shift? compare original network on: exact virtual state vs virtual state with constant DQ_REF joints (everything else exact)
def virtual_const(X, dq0, dq1, sc=1.0):
    o = X.copy().astype(float); o[:, 2] -= 0.014 * sc; o[:, 9] -= 0.028 * sc; o[:, 12] -= 0.028 * sc; o[:, 56] -= 0.028 * sc; o[:, 106] -= 0.028 * sc
    for r, dq in ((0, dq0), (1, dq1)):
        q = o[:, F[f'robot{r}_joint_pos']] + sc * dq
        o[:, F[f'robot{r}_joint_pos']] = q; o[:, F[f'robot{r}_joint_pos_cos']] = np.cos(q); o[:, F[f'robot{r}_joint_pos_sin']] = np.sin(q)
    return o
for lab, X in phase_sets.items():
    pE = preclip_of(W_orig, exact_z_virtual(X)); pC = preclip_of(W_orig, virtual_const(X, DQ_REF[0], DQ_REF[1])); pP = preclip_of(W_orig, virtual_const(X, *DQ_PH[lab]))
    pB1 = preclip_of(W_B, X); sv = np.median(s_sig(X.astype(float)))
    pO = preclip_of(W_orig, X)
    print(f'{lab:28s} (s {sv:.2f}) rms over 16 outputs vs exact: constant DQ_REF {np.sqrt(np.mean((pC - pE)**2)):.2f} | phase-mean dq {np.sqrt(np.mean((pP - pE)**2)):.2f} | B (actual s) {np.sqrt(np.mean((pB1 - pE)**2)):.2f} | original (no shift) {np.sqrt(np.mean((pO - pE)**2)):.2f}')
```