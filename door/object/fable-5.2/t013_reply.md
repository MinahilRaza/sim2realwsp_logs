HYPOTHESIS: The target lever is physically smaller than the training lever (the target hand occupies space that the training lever fills), so the palm and fingers engage it differently and the hand slides off during the turn.

Run 12 shows that during the turn the training hand stays 0-2 mm from the nominal lever surface, as expected for a contact, while the target hand sits 12-15 mm inside the nominal lever volume at the same handle angle. In target the fingers are symmetric at about ±0.02 m around a grip site 3 cm in front of the lever axis, so the door-side finger would be inside a nominal-size lever. In the target stall (t=128-170 of episode 2) the arm actions also drop from about 1.0 to 0.4 as the hand drifts outward, and the handle then springs back from 0.79 to 0 in about 25 steps. To map what is actually there, I will carve a voxel grid in the handle frame: every voxel the hand model occupies at any time cannot be lever. Doing this for target and for the matched training episodes will show the surviving lever volume in each, and so which dimension changed (length, thickness or height) and by how much.

```python
# voxel carving in handle frame (origin = handle site). A voxel occupied by the (slightly eroded) hand at any time cannot be lever.
gx = np.arange(-0.135, 0.045, 0.003); gy = np.arange(-0.027, 0.0271, 0.003); gz = np.arange(-0.033, 0.0331, 0.003)
GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing='ij'); VOX = np.c_[GX.ravel(), GY.ravel(), GZ.ravel()]
ER = 0.002
def carve(D, eps, qmax=1.3):
    carved = np.zeros(len(VOX), bool)
    for i in eps:
        o = D['obs'][i]
        loc = eef_local(D, i)
        ts = np.where((np.linalg.norm(loc, axis=1) < 0.12) & (np.abs(o[:, 13]) < qmax))[0]
        if len(ts) == 0: continue
        Rw = handle_frames(D, i)[ts]; Re = quat_to_R_batch(o[ts, 52:56])
        origin = o[ts, 49:52] - 0.097 * Re[:, :, 2]
        A = np.einsum('tji,tjk->tik', Rw, Re); off = np.einsum('tji,tj->ti', Rw, origin - o[ts, 3:6])
        for c0 in range(0, len(ts), 40):
            sl_ = slice(c0, c0 + 40)
            # voxel coordinates in hand frame: A^T (vox - off)
            Ph = np.einsum('tik,tni->tnk', A[sl_], VOX[None] - off[sl_][:, None, :])
            f1 = o[ts[sl_], 60][:, None]; f2 = o[ts[sl_], 61][:, None]
            palm = (np.abs(Ph[..., 0]) < 0.0316 - ER) & (np.abs(Ph[..., 1]) < 0.102 - ER) & (Ph[..., 2] > 0.035) & (Ph[..., 2] < 0.066 - ER)
            fz = (Ph[..., 2] > 0.066 - ER) & (Ph[..., 2] < 0.112 - ER) & (np.abs(Ph[..., 0]) < 0.0105 - ER)
            fa = fz & (Ph[..., 1] > f1 + ER) & (Ph[..., 1] < f1 + 0.014 - ER)
            fb = fz & (Ph[..., 1] < f2 - ER) & (Ph[..., 1] > f2 - 0.014 + ER)
            carved |= (palm | fa | fb).any(axis=0)
    return carved.reshape(GX.shape)
t0_ = time.time()
C_tg = carve(TG, range(20)); C_tr = carve(TR, range(100))
print('carving time', time.time() - t0_)
nominal = ((GX > -0.125) & (GX < 0.025) & (np.abs(GY) < 0.015) & (np.abs(GZ) < 0.02))
print('nominal lever voxels', nominal.sum(), 'carved in train', (C_tr & nominal).sum(), 'carved in target', (C_tg & nominal).sum())
# profile: for each x slice, fraction of nominal cross-section carved
print('\n x(mm) | train carved frac | target carved frac  (of nominal lever cross-section)')
for ix, x in enumerate(gx):
    m = nominal[ix]
    if m.sum() == 0: continue
    print(f'{x*1000:7.1f} | {(C_tr[ix] & m).sum() / m.sum():.2f} | {(C_tg[ix] & m).sum() / m.sum():.2f}')
```