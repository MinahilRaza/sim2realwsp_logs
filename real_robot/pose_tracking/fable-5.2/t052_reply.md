HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback, passed to the arm by the robot's 0.2 s look-ahead and held for five steps at a time, has a loop gain above 1 and produces the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The path comparison shows no added contact risk that I can detect. The minimum distance of the fingertip and wrist to the body's centre line is unchanged or slightly larger with the saved policy (0.196 and 0.221 m against 0.194 and 0.188 m), and for the goal whose training rollout ended in contact the clearance is the same or better. The fingertip does go lower for 18 goals, by up to 0.078 m, with a minimum height of 0.169 m against 0.214 m; I expect this is the fingertip now reaching low goals it used to stop above, but I have not verified that per goal, and 0.17 m is still well clear of the ground. Joint paths differ from the original by a median of 0.21 rad at most during the reach. Three items remain before I conclude. I will look at the goal 0 hold point of the saved policy to see what limits it (joint limits, error direction). I will report in which task phases the actions change on the recorded observations of both environments. And I will run the saved policy in the training-side model at arm delays of 0, 0.1 and 0.2 s, the range used in PPO training, to check it is not tied to the 0.04 s delay.

```python
# 1) goal 0 hold point of the saved policy
tb0 = LG[0]['current_target_b'][-50:].mean(0); H0 = HOLD[0]
for name, Wv in [('original', Wn), ('saved', Wsaved)]:
    q, a, e, res = fixed_point(Wv, tb0, H0['q'], H0['a'], f1x=F1X_T, base=BASE_T)
    print(f'goal 0 ({name}): hold error {np.linalg.norm(e):.3f} e {np.round(e, 3)} | q {np.round(q, 2)} | arm actions {np.round(a[:6], 2)} | body cmds {np.round(a[6:], 2)}')
sh = np.array([0.292, 0, 0.188]); print('  goal distance from shoulder %.3f m; fully straight arm reaches about %.3f m; lower limit el0 = %.2f, upper sh1 = %.2f' % (np.linalg.norm(tb0 - sh), 0.3385 + np.hypot(0.4033, 0.075) + np.hypot(0.11745 + 0.104684, 0.01482 - 0.053345), LO[2], HI[1]))
tipcheck = [(np.round(np.linalg.norm(tb0 - fk(np.r_[np.array([q[0], q[1], el0, q[3], q[4], q[5]]), F1X_T])[0]), 3)) for el0 in (q[2], q[2] - 0.1, q[2] - 0.2)]
print('  distance to goal if only the elbow straightened by 0 / 0.1 / 0.2 rad from the saved hold point:', tipcheck)

# 2) where do the actions change? recorded observations, open loop (recorded action history), joint target change in rad
def phase_change(D, L, ks, first_near):
    reach = []; hold = []
    for k in ks:
        n = min(int(L[k]), 400); fn = int(first_near[k]) if first_near[k] >= 0 else n
        da = np.abs(np.clip(fwd_batch(Wsaved, D['obs'][k, :n]), -1, 1)[:, :6] - np.clip(D['actions'][k, :n, :6], -1, 1))*HALF
        if fn > 5: reach.append(da[:fn].mean(0))
        if n - fn > 20: hold.append(da[fn + 10:].mean(0))
    return np.mean(reach, 0), np.mean(hold, 0)
def first_near_of(D, L):
    out = []
    for k in range(len(L)):
        d = np.linalg.norm(D['obs'][k, :int(L[k]), b5+17:b5+20], axis=1)/5; i = np.where(d < 0.05)[0]; out.append(i[0] if len(i) else -1)
    return np.array(out)
for name, D, L in [('training rollouts', R, LR), ('target rollouts', T, LT)]:
    fnr = first_near_of(D, L); rc, hc = phase_change(D, L, range(len(L)), fnr)
    print(f'{name}: mean |joint target change| saved vs original (rad, sh0..wr1): reach phase {rc.round(3)} | after first near {hc.round(3)}')

# 3) training-side model at other arm delays
print('training-side model, arm delay sweep (successes of 100, oscillating):')
for dsteps in [0, 2, 5, 10]:
    a = sim_train_batch2(Wn, TGT_tr, Q0_tr, AH0_tr, F1_tr, delay=dsteps); b = sim_train_batch2(Wsaved, TGT_tr, Q0_tr, AH0_tr, F1_tr, delay=dsteps)
    print(f'  delay {dsteps*0.02:.2f} s: original {a["ok"].sum():3d} (osc {(a["vmax"] > 0.2).sum()}) | saved {b["ok"].sum():3d} (osc {(b["vmax"] > 0.2).sum()}), latched {b["latched"].sum()}')
```