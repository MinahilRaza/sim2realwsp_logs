HYPOTHESIS: The target environment corrupts the pot-position measurement only: a constant bias of +0.0098 m (≈1 cm) in world x plus zero-mean, temporally independent Gaussian noise of ≈2.9 mm per axis, with the same error sample appearing in pot_pos, handle0_xpos, handle1_xpos, gripper0_to_handle0 and gripper1_to_handle1; the arms therefore servo to a point 1 cm off the real handles and robot0's fingers often do not close on handle0.

Run 5 confirmed this in the untouched window: bias (0.0098, -0.0003, -0.0001) m with standard error 0.0002, noise std (0.0029, 0.0028, 0.0028) m, lag-1 autocorrelation ≈ 0, near-Gaussian, the per-episode means scatter exactly as expected for iid noise (so the bias is a single constant, not per-episode), no dependence on pot yaw (world frame), and pot_quat plus every robot field are clean. The relation handle − eef = gripper_to_handle holds to 1e-7 in both environments, so the same error is injected into all five pot-related fields. What I still need is evidence that the bias persists after contact (not only in the first 15 steps) and how it leads to the missed grasp. I will use the grasp geometry: while a robot's two finger pads touch the handle, the true grip-site-to-handle offset is tightly constrained along the finger closing axis, so I express gripper_to_handle in the gripper's local frame for steps with the grasp flag on and test whether subtracting the 1 cm world-x bias from target values makes the distribution match training. I also check second differences of pot_pos late in the episode to confirm the noise persists.

```python
open('/work/notes.md', 'a').write("""
## Run 3-5 findings (diagnosis)
- Pot geometry identical (handles at +-0.155 m, 0.06 up in pot frame). Robot obs clean (identical roughness, cos/sin consistent).
- TARGET = corrupted pot position measurement: bias (+0.0098, -0.0003, -0.0001) m (se 0.0002) in WORLD x,
  plus iid Gaussian per-step noise std ~0.0029 m per axis (lag-1 autocorr ~0), measured in steps 0-14 where true pot = matched train pot.
- Same error sample in pot_pos(0-2), handle0_xpos(7-9), handle1_xpos(10-12), gripper0_to_handle0(13-15), gripper1_to_handle1(16-18). pot_quat clean.
- Candidate fix A: b0 -= W0[:, [0,7,10,13,16]] @ (bias_x / std) (exact removal of constant bias at input layer).
""")

def qrot_inv(q, v):
    # rotate world vector v into local frame of quaternion q (x,y,z,w): R^T v
    R = quat_to_mat(q)
    return np.einsum('...ji,...j->...i', R, v)

gi = {0: phase_names.index('grasp0'), 1: phase_names.index('grasp1')}
bias = np.array([0.0098, 0.0, 0.0])
for r in (0, 1):
    res = {}
    for name, obs, ph in (('train', obs_tr, tr['phases']), ('target', obs_tg, tg['phases'])):
        o = obs.astype(np.float64)
        # obs[t+1] is the state after step t, phases[t] refer to after step t
        g = o[:, 1:, sl(f'gripper{r}_to_handle{r}')]
        q = o[:, 1:, sl(f'robot{r}_eef_quat')]
        m = ph[:, :-1, gi[r]]
        loc = qrot_inv(q[m], g[m])
        res[name] = (loc, q[m], g[m])
        print(f'robot{r} {name}: n={m.sum()}  local g_to_h while grasped: mean {np.round(loc.mean(0), 4)}  std {np.round(loc.std(0), 4)}   world mean {np.round(g[m].mean(0), 4)}')
    loc_c = qrot_inv(res['target'][1], res['target'][2] - bias)
    print(f'robot{r} target, bias removed: local mean {np.round(loc_c.mean(0), 4)}  std {np.round(loc_c.std(0), 4)}   world mean {np.round((res["target"][2]-bias).mean(0), 4)}')

# noise persistence late in episode: second differences of pot_pos for steps 300-500 in episodes that hold the pot
for name, pp in (('train', pp_tr[jm]), ('target', pp_tg)):
    d2 = np.diff(pp[:, 300:], 2, axis=1)
    print(name, 'std of 2nd difference of pot_pos t>=300 (x,y,z):', np.round(d2.std((0, 1)), 5), ' implied iid noise std = /sqrt(6):', np.round(d2.std((0, 1)) / np.sqrt(6), 5))
```