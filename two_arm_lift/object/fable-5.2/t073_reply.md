HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls (pressing harder than it would in training, because its shoulder command also depends on absolute height); at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 72 shows that differences between nearby strengths are now within the noise of 100-start yardsticks (about +-5 points). Robot0 is best around 2.9 to 3.05: lower values (2.2 to 2.6) reduce its clean touchdowns to 0.47 to 0.74, and 3.3 starts to hurt training and produce a few deadlocks. Robot1 is flat from about 1.2 to 2.0. I stop sweeping and fix the strengths by rule. Robot0's gamma stays at its a-priori definition, the mean of the training and target medians of its early shoulder drive (3.03). Robot1's gamma uses the same definition restricted to negative-yaw starts, the regime in which its early touchdown occurs (its drive there is weak; at positive yaw its drive is strong and its approach already works). This run computes that value from the recorded early states, builds and saves the final weights, and checks them with both yardsticks. For the comparison of fundamentally different fixes it also evaluates a physically motivated rescaling alternative with the same yardsticks and the hold check: shrinking both shoulder rows of W2 so the saturated descent becomes a slow one. I expect the rescaling to improve touchdowns somewhat but to cut the lifting effort, since the same rows carry the lift.

```python
neg_tr = yr_tr < 0; neg_tg = yr_tg < 0
e1_tr = float(np.median(PCB_tr[neg_tr, 3:13, 9])); e1_tg = float(np.median(PCB_tgB[neg_tg, 3:13, 9]))
g1_rule = 0.5 * (e1_tr + e1_tg)
print(f'robot1 early drive (t3-12, under B) over negative-yaw starts: train {e1_tr:.2f} (n={neg_tr.sum()}), target recorded {e1_tg:.2f} (n={neg_tg.sum()}) -> gamma1 {g1_rule:.3f}; gamma0 {gamB[0]:.3f}')
G_FINAL = {0: float(gamB[0]), 1: float(g1_rule)}
W_final2 = edit_shoulder_dir(W_B, d_B, mref_B, G_FINAL)
fz2 = eval_cand('FINAL B + A', W_final2); ct2 = contact_eval('FINAL B + A', W_final2)
print('      TARGET entered by yaw:', cr_yaw(ct2)); print('      TRAIN  entered by yaw:', cr_yaw(ct2, 'TRAIN'))
print('      TARGET clean by yaw:  ', per_yaw(fz2, 'TARGET'))
# alternative family: rescale shoulder rows (with B), two strengths
ALT = {}
for k_ in (0.5, 0.3):
    Ws = {k: v.copy() for k, v in W_B.items()}
    for j in (1, 9): Ws['W2'][j] *= k_; Ws['b2'][j] *= k_
    ALT[k_] = Ws
    _ = eval_cand(f'ALT shoulder rows x{k_} (+B)', Ws); _ = contact_eval(f'ALT shoulder rows x{k_} (+B)', Ws)
hold_report('TARGET recorded hold states', oh_t, (('B', W_B), ('FINAL', W_final2), ('ALT x0.5', ALT[0.5]), ('ALT x0.3', ALT[0.3])))
# lift-phase effort: both grasped, pot on table (target): intended vertical motion
X_ = obs_tg[M_tg['grasp']]
for nm, Wx in (('orig', W_orig), ('B', W_B), ('FINAL', W_final2), ('ALT x0.5', ALT[0.5]), ('ALT x0.3', ALT[0.3])):
    i0, i1, g0_, g1_ = intended(Wx, X_); print(f'  target, both grasped on table: {nm:9s} intended dz mm/step r0 {np.median(i0[..., 2])*1000:+.1f} r1 {np.median(i1[..., 2])*1000:+.1f}; grip>0 {np.mean(g0_ > 0):.2f}/{np.mean(g1_ > 0):.2f}')
for k in ('W0', 'b0', 'W2', 'b2'):
    save_edit(k, W_final2[k].astype(W_orig[k].dtype))
Wc = current_weights(); print('saved; max diff to intended:', max(np.abs(np.asarray(Wc[k], float) - W_final2[k]).max() for k in W_orig), '| edited:', edited())
if os.path.exists('/work/best_2'): shutil.rmtree('/work/best_2')
shutil.copytree('/work/edited', '/work/best_2'); print('copied to /work/best_2')
```