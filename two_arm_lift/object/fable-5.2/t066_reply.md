HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 65 shows what the recorded steep-yaw robot1 episodes look like. In the target it touches down as early as step 10 while 73 to 89 mm inside the handle and rests on the rim (height +18 to +21 mm) for a long time. In two of five cases it later recovers through a learned behaviour (close the gripper, descend, reopen, grasp at steps 150 to 300); in training the same seeds descend beside the pot and slide outward along the side bar while going down. That path is blocked by the wider body in the target and a delay cannot change it, so I accept this residual and keep robot1's gamma at 1.97. A more important open check concerns the last part of the descent. The predictor froze arms at touchdown, so I have not verified that with the edit a cleanly arriving gripper continues from bar-top height down to grasp height and closes. A deadlock just above the handle is conceivable if the phase projection is still about 0.4 there. This run uses the contact-free predictor without freezing, for the saved weights and the original, on both start sets. For each robot I record when the gripper first passes +20 mm, 0 mm and -8 mm relative to the handle and when the fingers start closing. The edit passes if the gap between touchdown and grasp height is about as short as for the original policy in training (about 10 steps) and nearly all cases get there.

```python
def descent_times(name, Wx, o_init, b, n_steps=160):
    P, A_ = free_rollout_freeze(lambda o: policy_act(Wx, o.astype(np.float32)), o_init, n_steps, b, freeze=False)
    line = f'{name:34s}'
    for r in (0, 1):
        z = rel_path(P, r, b)[..., 2] * 1000; f_ = P[:, :, 65 + 50*r] * 1000; grip_cmd = A_[:, :, 8*r + 7]
        def first(cond):
            return np.where(cond.any(1), cond.argmax(1), -1)
        t20 = first(z <= 20.5); t0_ = first(z <= 0); tm8 = first(z <= -8); tcl = first(grip_cmd > 0) ; tf = first(f_ < 25)
        ok = (t20 >= 0) & (tm8 >= 0)
        line += f' | r{r}: reach +20 {np.mean(t20 >= 0):.2f} (t med {np.median(t20[t20 >= 0]):.0f}), reach 0 {np.mean(t0_ >= 0):.2f}, reach -8 {np.mean(tm8 >= 0):.2f}; steps +20 -> -8 med {np.median((tm8 - t20)[ok]):.0f} p90 {np.percentile((tm8 - t20)[ok], 90):.0f}; first close cmd t med {np.median(tcl[tcl >= 0]):.0f}; fingers <25mm t med {np.median(tf[tf >= 0]) if (tf >= 0).any() else np.nan:.0f} share {np.mean(tf >= 0):.2f}; z at first close cmd med {np.median(z[np.arange(len(z)), np.maximum(tcl, 0)][tcl >= 0]):+.0f} mm'
    print(line); return P, A_
_ = descent_times('TRAIN  original', W_orig, init_R, 0.07)
_ = descent_times('TARGET original', W_orig, init_T, 0.084)
Pf_T, Af_T = descent_times('TARGET saved edit (B + A x1.0)', W_final1, init_T, 0.084)
Pf_R, Af_R = descent_times('TRAIN  saved edit (B + A x1.0)', W_final1, init_R, 0.07)
_ = descent_times('TARGET B + A x1.15', make_AB(1.15), init_T, 0.084)
# recorded reference: steps from touchdown height to grasp height in training rollouts
for r in (0, 1):
    z = rel_path(obs_tr.astype(float), r, 0.07)[..., 2] * 1000
    t20 = np.where((z <= 20.5).any(1), (z <= 20.5).argmax(1), -1); tm8 = np.where((z <= -5).any(1), (z <= -5).argmax(1), -1); ok = (t20 >= 0) & (tm8 >= 0)
    print(f'TRAIN recorded r{r}: reach +20 at t med {np.median(t20[t20 >= 0]):.0f}; reach -5 share {np.mean(tm8 >= 0):.2f}; steps +20 -> -5 med {np.median((tm8 - t20)[ok]):.0f} p90 {np.percentile((tm8 - t20)[ok], 90):.0f}; final z (t=60) med {np.median(z[:, 60]):+.0f}')
```