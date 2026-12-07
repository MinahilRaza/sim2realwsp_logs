HYPOTHESIS: the cube is about three times heavier in the target environment; the policy's grasp and hold (off-centre pinches, a gripper command whose sign dithers during the hold so the squeeze is repeatedly relaxed, and lift/hold actions sized for the light cube) tolerate the light cube but let the heavy cube creep, tilt, drop or sag.

The last run established how the gripper is driven: finger speed is the same for a7 = +0.05 and a7 = +1 (about 7 mm of opening per step either way), and an internal state u in [-1, 1] that integrates 0.2·sign(a7) per step explains the free finger opening with correlation -0.997. So only the sign of a7 matters, and every negative a7 step during a hold backs the finger target off by a fifth of its range, which lowers the squeeze. I used a remembered robosuite detail here (Panda gripper integrates the command sign with speed 0.2); the data agree with it. Now I will reconstruct u for every step, calibrate the finger target against u in free motion, and then measure during holds how much the squeeze (actual opening minus commanded opening) is relaxed in each environment and whether cube creep and drops follow low-squeeze moments. If creep per step and drop onsets are concentrated where u is low, strengthening the hold-phase gripper command is justified; if creep is independent of u, the gripper command is not the lever and I should focus on the lift/hold arm actions and grasp centring.

```python
def integ_u(a7, speed=0.2, u0=0.0):
    u = np.zeros_like(a7); cur = np.full(a7.shape[0], u0)
    for t in range(a7.shape[1]):
        cur = np.clip(cur + speed * np.sign(a7[:, t]), -1, 1)
        u[:, t] = cur            # command state after applying action t (governs motion during step t)
    return u

uT, uG = integ_u(Ta[..., 7]), integ_u(Ga[..., 7])
opT = To[..., 56] - To[..., 57]; opG = Go[..., 56] - Go[..., 57]

# calibrate: in free motion after settling (u constant for >= 4 steps), opening vs u
m = np.zeros_like(uT, dtype=bool)
for k in range(4, 499):
    m[:, k] = (np.abs(uT[:, k] - uT[:, k-4]) < 1e-9) & (np.linalg.norm(To[:, k, 7:10], axis=-1) > 0.06)
for uv in np.unique(np.round(uT[m], 2)):
    mm = m & (np.abs(uT - uv) < 1e-6)
    print(f' settled free: u={uv:+.1f} n={mm.sum():5d} opening next step mean {opT[:, 1:][mm[:, :-1]].mean():.4f}')

# hold statistics: commanded opening = 0.04*(1-u); squeeze = actual opening - commanded opening
def hold_table(O, A, u, op, name, eps):
    print(f'\n{name}: per-episode hold stats (cube z>0.84, steps where lifted)')
    print(' ep | n hold | frac a7<0 | mean u | frac u<=0.6 | min u | creep g2c z mm/100 steps | opening change mm/100 steps | drops')
    out = []
    for e in eps:
        lifted = O[e, :, 2] > 0.84
        if lifted.sum() < 50: continue
        idx = np.where(lifted)[0]
        # longest contiguous lifted segment
        segs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        seg = max(segs, key=len)
        if len(seg) < 50: continue
        s0, s1 = seg[10], seg[-5]
        n = s1 - s0
        creep = (O[e, s1, 9] - O[e, s0, 9]) / n * 100 * 1000
        dop_ = (op[e, s1] - op[e, s0]) / n * 100 * 1000
        fneg = (A[e, s0:s1, 7] < 0).mean()
        out.append((e, n, fneg, u[e, s0:s1].mean(), (u[e, s0:s1] <= 0.6 + 1e-9).mean(), u[e, s0:s1].min(), creep, dop_, len(segs) - 1 + int(not lifted[-1])))
    df = pd.DataFrame(out, columns=['ep', 'n', 'frac_a7neg', 'mean_u', 'frac_u_le0.6', 'min_u', 'creep_mm_per100', 'dopen_mm_per100', 'drops'])
    return df

dT = hold_table(To, Ta, uT, opT, 'TRAIN', range(100))
dG = hold_table(Go, Ga, uG, opG, 'TARGET', range(20))
print(dT.head(20).round(3).to_string(index=False))
print(dG.round(3).to_string(index=False))
print('\ntrain  (100 eps): mean frac a7<0 %.3f, mean u %.3f, mean creep %.3f mm/100 steps, corr(creep, mean_u) %.3f' % (dT.frac_a7neg.mean(), dT.mean_u.mean(), dT.creep_mm_per100.mean(), np.corrcoef(dT.creep_mm_per100, dT.mean_u)[0, 1]))
print('target (20 eps) : mean frac a7<0 %.3f, mean u %.3f, mean creep %.3f mm/100 steps, corr(creep, mean_u) %.3f' % (dG.frac_a7neg.mean(), dG.mean_u.mean(), dG.creep_mm_per100.mean(), np.corrcoef(dG.creep_mm_per100, dG.mean_u)[0, 1]))
```