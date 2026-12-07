HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy follows a learned spatial approach path, descending at a saturated shoulder rate and placing the gripper horizontally as a function of its perceived height, both referenced to the training handle height; in the target the fingers therefore reach bar-top height about 10 steps early with the gripper still about 5 cm inside the handle bar, land on the rim or a bar and stay pressed there, and the absolute hold height leaves little lift clearance.

Two informative results. Slowing only the vertical part of the command does not restore alignment either (51-59% clean touchdowns for robot0, 56-73% for robot1): with a slower descent the horizontal progress slows too, so the gripper is still 3-4 cm inside the bar when it touches down. Together with the earlier finding that a perceived lower height doubles the outward command, this says the horizontal placement is tied to perceived height, i.e. the policy follows a path in space, not a schedule in time. A phase direction does exist in the second hidden layer (approach states project at 0.8-1.1, hold states at -0.1 to 0.2, with a smooth transition in between). The consequence for the fix is that the perceived height above the handle must be stretched, not just shifted: the real 3.3 cm from home to bar-top should be read as the 6.1 cm the policy expects, so that its path ends aligned at the real bar top; because the perceived descent then runs faster than the horizontal motion can follow, the descent also has to be slowed by about the same factor. I will test this combination with exact virtual observations in the predictor (stretch alone, and stretch with the shoulder command reduced), before turning anything into weights.

```python
Z_HOME_REL_TR = 1.0106 - 0.930      # training: home height above handle site (mean home eef z 1.0106)
Z_HOME_REL_TG = 1.0106 - 0.958      # target
def stretch_params(z_ref):
    lam = (Z_HOME_REL_TR - z_ref) / (Z_HOME_REL_TG - z_ref); return lam
for zr in (0.008, 0.014, 0.020): print(f'z_ref {zr}: lambda = {stretch_params(zr):.3f}')

def virt_stretch(obs, lam, z_ref, db=DB, radial=True):
    """exact virtual observation with vertical stretch of the gripper height above its handle:
    rel' = z_ref + lam*(rel - z_ref), handles lowered by 2db, radial shift of db toward the pot centre (optional)"""
    o = obs.copy()
    h0 = obs[..., F['handle0_xpos']]; h1 = obs[..., F['handle1_xpos']]; c = obs[..., F['pot_pos']]
    u = (h0 - h1) / np.linalg.norm(h0 - h1, axis=-1, keepdims=True); ez = np.array([0, 0, 1.0])
    axis = ((h0 + h1) / 2 - c); axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    rad = db if radial else 0.0
    o[..., F['pot_pos']] = c + db * axis - 2 * db * ez
    hv = {0: h0 - rad * u - 2 * db * ez, 1: h1 + rad * u - 2 * db * ez}
    for r in (0, 1):
        o[..., F[f'handle{r}_xpos']] = hv[r]
        g = obs[..., F[f'gripper{r}_to_handle{r}']].copy()
        rel = -g[..., 2]; g[..., 2] = -(z_ref + lam * (rel - z_ref))
        e_new = hv[r] - g
        D = e_new - obs[..., F[f'robot{r}_eef_pos']]
        qn = ik_shift(obs[..., F[f'robot{r}_joint_pos']], r, D)
        o[..., F[f'robot{r}_joint_pos']] = qn; o[..., F[f'robot{r}_joint_pos_cos']] = np.cos(qn); o[..., F[f'robot{r}_joint_pos_sin']] = np.sin(qn)
        o[..., F[f'robot{r}_eef_pos']] = e_new; o[..., F[f'gripper{r}_to_handle{r}']] = g
    return o

# sanity: virtual initial state vs training initial state for matched seeds (should be nearly identical apart from the radial shift)
ov0 = virt_stretch(init_T, stretch_params(0.014), 0.014)
print('virtual target init vs train init: eef0 diff mean', (ov0[:, F['robot0_eef_pos']] - obs_tr[:, 0, F['robot0_eef_pos']]).mean(0).round(4), ' max |z diff|', np.abs(ov0[:, 56] - obs_tr[:, 0, 56]).max().round(4),
      ' handle0 z', ov0[:, 9].mean().round(4), ' g2h0_z virtual', ov0[:, 15].mean().round(4), ' train', obs_tr[:, 0, 15].mean().round(4))

print('\nexact stretch virtualisation in the predictor, TARGET starts (100 seeds), b=0.084')
for zr in (0.014,):
    lam = stretch_params(zr)
    sfn = lambda o, lam=lam, zr=zr: policy_act(W_orig, virt_stretch(o, lam, zr))
    for k in (1.0, 0.75, 0.6, 0.5):
        P_s, _ = free_rollout(scaled_shoulder(sfn, k), init_T, 70); _ = td_summary(f'stretch zref {zr} lam {lam:.2f}, shoulder x{k}', P_s, 0.084)
        if k in (1.0, 0.6): path_summary(f'   path (shoulder x{k})', P_s, ts=(0, 10, 20, 30, 40))
```