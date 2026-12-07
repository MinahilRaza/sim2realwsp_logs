HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handles 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy's descent, gripper-closing and hold heights are referenced mostly to its own joint angles (absolute), so the open gripper lands on the raised, wider rim and stalls there, and lifts end with too little clearance.

The last probes show where the vertical reference is read: lowering the perceived gripper by 2.8 cm raises the gripper-close command by about +0.6, of which the joint-angle inputs carry about 60% and the gripper-to-handle vector about 40%, while eef_pos contributes almost nothing; the hold height is the same absolute handle height in both environments (about 1.08-1.09 m), and nothing indicates a heavier pot. This suggests a coordinate-change fix: since the larger pot is, from each gripper's point of view, a training pot whose handle and rim are displaced by D = 1.4 cm radially outward and 2.8 cm up, the network should read its inputs through the inverse displacement (handles and each gripper shifted by -D, pot centre shifted accordingly, joint angles shifted by the matching inverse-kinematics offset), so that it perceives exactly a training scene. I will first build this virtual observation exactly (with numerical inverse kinematics, not yet as a weight edit) and test the idea: the virtual target observations should have training geometry, and the original network applied to them at the recorded target stall states and early approach states should command different motion than it does on the raw observations. If the virtual scenes are not training-like or the actions do not change in the expected direction, the idea is refuted.

```python
DB = 0.014   # measured growth of the body half-size (0.084 - 0.070)

def virt_exact(obs, db=DB):
    """exact virtual 'training-pot' observation for a target observation: handles/grippers shifted by -D_i,
    D0 = +db*u + 2db*ez, D1 = -db*u + 2db*ez, u = unit vector handle1->handle0; joints by exact IK (orientation kept)"""
    o = obs.copy()
    h0 = obs[..., F['handle0_xpos']]; h1 = obs[..., F['handle1_xpos']]; c = obs[..., F['pot_pos']]
    u = (h0 - h1) / np.linalg.norm(h0 - h1, axis=-1, keepdims=True)
    ez = np.array([0, 0, 1.0])
    D0 = db * u + 2 * db * ez; D1 = -db * u + 2 * db * ez
    axis = ((h0 + h1) / 2 - c); axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)   # pot up axis
    o[..., F['pot_pos']] = c + db * axis - 2 * db * ez
    o[..., F['handle0_xpos']] = h0 - D0; o[..., F['handle1_xpos']] = h1 - D1
    for r, D in ((0, D0), (1, D1)):
        q = obs[..., F[f'robot{r}_joint_pos']]
        qn = ik_shift(q, r, -D)
        o[..., F[f'robot{r}_joint_pos']] = qn; o[..., F[f'robot{r}_joint_pos_cos']] = np.cos(qn); o[..., F[f'robot{r}_joint_pos_sin']] = np.sin(qn)
        o[..., F[f'robot{r}_eef_pos']] = obs[..., F[f'robot{r}_eef_pos']] - D
    return o

ov = virt_exact(obs_tg)
h0l, h1l = handle_local(ov)
print('virtual target obs: handle0 local', h0l.reshape(-1, 3).mean(0), h0l.reshape(-1, 3).std(0), ' handle1 local', h1l.reshape(-1, 3).mean(0))
print('virtual pot z at t=0:', ov[:, 0, 2].mean(), ' virtual handle z at t=0:', ov[:, 0, 9].mean())
for r in (0, 1):
    p, _ = fk_eef(ov[..., F[f'robot{r}_joint_pos']], r)
    print(f'robot{r}: FK(virtual joints) - virtual eef: max abs', np.abs(p - ov[..., F[f"robot{r}_eef_pos"]]).max(), ' g2h consistency', np.abs(ov[..., F[f'handle{r}_xpos']] - ov[..., F[f'robot{r}_eef_pos']] - ov[..., F[f'gripper{r}_to_handle{r}']]).max())
    print('   joint shift (virtual - real) mean', (ov[..., F[f'robot{r}_joint_pos']] - obs_tg[..., F[f'robot{r}_joint_pos']]).reshape(-1, 7).mean(0), ' std', (ov[..., F[f'robot{r}_joint_pos']] - obs_tg[..., F[f'robot{r}_joint_pos']]).reshape(-1, 7).std(0))

# how training-like are the virtual observations? nearest-neighbour distance in normalised space to the training set (subsampled),
# for raw target obs vs virtual target obs vs held-out train obs
from sklearn.neighbors import NearestNeighbors
Xtr = normalize(obs_tr[:80].reshape(-1, 119)); nnm = NearestNeighbors(n_neighbors=1).fit(Xtr)
def nn_d(o): return nnm.kneighbors(normalize(o.reshape(-1, 119)))[0][:, 0]
for name, sl in (('t=0..12', slice(0, 13)), ('t=13..60', slice(13, 61)), ('t=61..499', slice(61, 500))):
    print(f'{name}: NN dist to train (median/90%)  held-out train {np.percentile(nn_d(obs_tr[80:, sl]), [50, 90])}  raw target {np.percentile(nn_d(obs_tg[:, sl]), [50, 90])}  virtual target {np.percentile(nn_d(ov[:, sl]), [50, 90])}')

# original network on virtual vs raw observations at recorded target states: intended motion in the pot frame (radial = away from pot centre, for each robot)
def radial_z(i_vec, obs, r):
    h0 = obs[..., F['handle0_xpos']]; h1 = obs[..., F['handle1_xpos']]
    u = (h0 - h1) / np.linalg.norm(h0 - h1, axis=-1, keepdims=True); u = u if r == 0 else -u
    return np.einsum('...i,...i->...', i_vec, u) * 1000, i_vec[..., 2] * 1000
for name, sel, sl in (('target ALL, t=0..5', np.arange(20), slice(0, 6)), ('target ALL, t=8..14', np.arange(20), slice(8, 15)), ('target FAIL stall t=30..100', fail_i, slice(30, 101))):
    o_raw = obs_tg[sel][:, sl]; o_v = ov[sel][:, sl]
    r_raw = intended(W_orig, o_raw); r_v = intended(W_orig, o_v)
    for r in (0, 1):
        a, b = radial_z(r_raw[r], o_raw, r); c, d = radial_z(r_v[r], o_raw, r)
        print(f'{name} robot{r}: raw obs -> radial-out {np.median(a):+6.1f} mm, z {np.median(b):+6.1f} mm, grip {np.median(r_raw[2+r]):+.2f} | virtual obs -> radial-out {np.median(c):+6.1f} mm, z {np.median(d):+6.1f} mm, grip {np.median(r_v[2+r]):+.2f}')
```