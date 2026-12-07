HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The carving helper marks every voxel in the handle frame that the (slightly shrunken) palm or finger volumes passed through; a carved voxel inside the nominal lever proves the lever is absent there. The stored grid is only 3 mm, which is too coarse for a tip estimate I need to within about 2 mm. I will rerun the carving on a 1 mm grid restricted to the region around the expected tip (-45 to +5 mm along the lever, the nominal cross-section in the other two directions), for target and training episodes separately, and print the carved fraction of the nominal cross-section per 1 mm slice together with which part of the cross-section survives. The training result is the control (it must stay almost uncarved up to the nominal tip). The target slice where the carved fraction drops from 100% gives the upper bound on the tip position.

```python
# fine carving near the expected tip (1 mm grid), reusing the same hand model and erosion as carve()
gx_f = np.arange(-0.045, 0.0051, 0.001); gy_f = np.arange(-0.014, 0.0141, 0.002); gz_f = np.arange(-0.019, 0.0191, 0.002)
GXf, GYf, GZf = np.meshgrid(gx_f, gy_f, gz_f, indexing='ij'); VOXf = np.stack([GXf.ravel(), GYf.ravel(), GZf.ravel()], 1)
def carve_fine(D, eps, VOX_, qmax=1.3, er=ER, tmax=500):
    carved = np.zeros(len(VOX_), bool)
    for i in eps:
        o = D['obs'][i]; loc = eef_local(D, i)
        ts = np.where((np.linalg.norm(loc, axis=1) < 0.12) & (np.abs(o[:, 13]) < qmax) & (np.arange(500) < tmax))[0]
        if len(ts) == 0: continue
        Rw = handle_frames(D, i)[ts]; Re = quat_to_R_batch(o[ts, 52:56]); origin = o[ts, 49:52] - 0.097 * Re[:, :, 2]
        A = np.einsum('tji,tjk->tik', Rw, Re); off = np.einsum('tji,tj->ti', Rw, origin - o[ts, 3:6])
        for c0_ in range(0, len(ts), 25):
            sl_ = slice(c0_, c0_ + 25)
            Ph = np.einsum('tik,tni->tnk', A[sl_], VOX_[None] - off[sl_][:, None, :])
            f1 = o[ts[sl_], 60][:, None]; f2 = o[ts[sl_], 61][:, None]
            palm = (np.abs(Ph[..., 0]) < 0.0316 - er) & (np.abs(Ph[..., 1]) < 0.102 - er) & (Ph[..., 2] > 0.035) & (Ph[..., 2] < 0.066 - er)
            fz = (Ph[..., 2] > 0.066 - er) & (Ph[..., 2] < 0.112 - er) & (np.abs(Ph[..., 0]) < 0.0105 - er)
            fa = fz & (Ph[..., 1] > f1 + er) & (Ph[..., 1] < f1 + 0.014 - er); fb = fz & (Ph[..., 1] < f2 - er) & (Ph[..., 1] > f2 - 0.014 + er)
            carved |= (palm | fa | fb).any(axis=0)
    return carved.reshape(GXf.shape)
print("ER (erosion) =", ER)
t_start = time.time()
Cf_tg = carve_fine(TG, range(20), VOXf); Cf_tr = carve_fine(TR, list(np.where(suc_tr)[0][:40]), VOXf)
print("time %.1fs" % (time.time() - t_start))
print(" x(mm) | target carved frac | train carved frac | target: surviving cells z-range (mm) and y-range (mm)")
for ix_ in range(0, len(gx_f)):
    ct = Cf_tg[ix_]; surv = ~ct
    zr = (gz_f[np.where(surv.any(0))[0]] * 1e3) if surv.any() else np.array([]); yr = (gy_f[np.where(surv.any(1))[0]] * 1e3) if surv.any() else np.array([])
    if ix_ % 2 == 0 or (0.5 < ct.mean() < 1):
        print(f" {gx_f[ix_]*1e3:6.1f} | {ct.mean():.2f} | {Cf_tr[ix_].mean():.2f} | " + (f"z [{zr.min():+.0f},{zr.max():+.0f}] y [{yr.min():+.0f},{yr.max():+.0f}] n={surv.sum()}" if surv.any() else "none"))
```