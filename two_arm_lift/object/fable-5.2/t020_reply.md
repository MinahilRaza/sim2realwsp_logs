HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy descends feed-forward along a path timed in absolute robot coordinates, so its open fingers reach the height of the rim and bar tops about 10 steps too early (step 12-17 instead of 25), before horizontal alignment is finished, land on top of the rim or a bar and stay pressed there; the absolute hold height also leaves too little lift clearance.

The touchdown yardstick works on the recordings: in training the fingertips reach bar-top height at step 25 (median) with the pads typically 14-15 mm clear of any solid part, while in the target they arrive at step 12-17. In the target the clearance at touchdown separates outcomes almost perfectly: every robot/episode with more than about 4 mm clearance grasps within 51 steps (16 of 16), and those with less never grasp or grasp very late (apart from one borderline case). In training robot0 is more forgiving of low clearance, so the yardstick is a sufficient rather than necessary condition, which is fine for comparing edits. Next I will use the validated free-space predictor to compute this touchdown clearance for (a) the original policy from training starts, as a check against the recorded values, (b) the original policy from target starts for all 100 seeds, which should reproduce the poor clearance, and (c) the original network reading exact virtual observations (the coordinate change, full and vertical-only). If the coordinate change brings the predicted target clearance up to the training distribution, it is worth turning into a weight edit; if not, I need a different mechanism.

```python
def target_init_from_train(o_tr0, db=DB):
    """target-geometry initial observation for a training initial observation (same pot centre xy/yaw, same robot state)"""
    o = o_tr0.copy(); b0 = 0.07; hy = 0.1549
    R = quat_to_mat(o[..., F['pot_quat']]); c = o[..., F['pot_pos']] + np.array([0, 0, db])
    o[..., F['pot_pos']] = c
    for k, sgn in ((0, 1.0), (1, -1.0)):
        h = c + np.einsum('...ij,j->...i', R, np.array([0, sgn * (hy + db), 0.06 + db]))
        o[..., F[f'handle{k}_xpos']] = h
        o[..., F[f'gripper{k}_to_handle{k}']] = h - o[..., F[f'robot{k}_eef_pos']]
    return o

init_T = target_init_from_train(obs_tr[:, 0])
print('constructed target init vs recorded target init (20 seeds): max abs diff', np.abs(init_T[idx] - obs_tg[:, 0]).max())

def td_summary(name, P, b, grasp_first=None, show=True):
    res = {}
    for r in (0, 1):
        td = touchdown(P, r, b); ok = td['t'] >= 0; res[r] = td
        if show:
            g = P[np.arange(len(P)), np.maximum(td['t'], 0)]
            gl = g2h_local(g, r) * (np.array([1, 1, 1]) if r == 0 else np.array([-1, -1, 1]))
            print(f' {name} r{r}: touch in {ok.mean():.2f}; t_touch 10/50/90 {np.nanpercentile(td["t"][ok], [10, 50, 90])}; sd mm 10/25/50/75 {np.round(np.nanpercentile(td["sd"][ok], [10, 25, 50, 75]) * 1000, 1)}; share sd>4mm {(td["sd"][ok] > 0.004).mean():.2f}; straddle {td["straddle"][ok].mean():.2f}; g2h_local at touch median {np.round(np.median(gl[ok], 0) * 1000, 1)} mm')
    return res

N_STEPS = 45
print('\n(a) predictor, original policy, TRAIN starts, b=0.07  vs recorded train')
res_a = td_summary('pred', P_tr, 0.07); rec_a = td_summary('rec ', obs_tr[:, :60], 0.07)
for r in (0, 1):
    m = (res_a[r]['t'] >= 0) & (rec_a[r]['t'] >= 0)
    print(f'   r{r}: corr(pred sd, rec sd) = {np.corrcoef(res_a[r]["sd"][m], rec_a[r]["sd"][m])[0, 1]:.3f}; median |diff| {np.median(np.abs(res_a[r]["sd"][m] - rec_a[r]["sd"][m])) * 1000:.1f} mm; t_touch diff median {np.median(np.abs(res_a[r]["t"][m] - rec_a[r]["t"][m])):.1f}')
print('\n(b) predictor, original policy, TARGET starts (100 seeds), b=0.084')
P_b, _ = free_rollout(orig_fn, init_T, N_STEPS); res_b = td_summary('pred', P_b, 0.084)
rec_b = td_summary('rec (20)', obs_tg[:, :60], 0.084)
for r in (0, 1):
    print(f'   r{r}: pred sd on the 20 recorded seeds vs recorded sd: corr {np.corrcoef(res_b[r]["sd"][idx], rec_b[r]["sd"])[0, 1]:.3f}; median |diff| {np.median(np.abs(res_b[r]["sd"][idx] - rec_b[r]["sd"])) * 1000:.1f} mm')
print('\n(c) original network reading exact virtual observations (full coordinate change), TARGET starts')
virt_fn = lambda o: policy_act(W_orig, virt_exact(o))
P_c, A_c = free_rollout(virt_fn, init_T, N_STEPS); res_c = td_summary('virt', P_c, 0.084)
```