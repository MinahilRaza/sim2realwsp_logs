HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy's approach is a saturated joint motion toward a grasp posture referenced to the training handle height: the shoulder needs only about 0.092 rad to bring the fingers to bar-top height in the target (0.20 rad in training) but still runs at full speed, so the fingers arrive about 10 steps early with the gripper still about 5 cm inside the handle bar, land on the rim or a bar and stay pressed there; the absolute hold height additionally leaves little lift clearance.

The class-mean directions behave as hoped in the later phases but differ in how fast they fade before the grasp. The direction "early approach against closing, with lift and hold projected out" is flat in lift and hold (median projection -0.02 and 0.01) but fades too early (0.56 at steps 19-24), so subtracting it would slow only the first dozen steps. The direction "approach against post-grasp" fades too late (0.60 at steps 25-30, 0.30 at 35-40), so the shoulder would stop or reverse just above the handle. The natural definition in between is to take the moment the grasp is established as the zero point: early approach as 1, the step at which both grasps first hold as 0, lift and hold projected out. I will build that direction from per-episode grasp times and examine the modified shoulder command (original minus a multiple of the projection, with the multiple set so the early-approach mean equals 0.46) for both robots: its distribution in each phase on training states and on the early target states, raw and with the coordinate shift, and in particular how often it would be negative before the grasp.

```python
pfs = tr['phase_first_step']
both = (pfs[:, 2] >= 0) & (pfs[:, 3] >= 0); tg_both = np.maximum(pfs[:, 2], pfs[:, 3])
ep_g = np.where(both & (tg_both <= 90) & (tr['success'] == 1))[0]
m_grasp = np.stack([H1_tr[i, tg_both[i]:tg_both[i] + 3].mean(0) for i in ep_g]).mean(0)
print('episodes used for the grasp-established class:', len(ep_g), ' median step', np.median(tg_both[ep_g]))
# lift class: from lift onset to first success; hold class: after first success (successful episodes)
lift_rows = np.concatenate([H1_tr[i, pfs[i, 4]:max(pfs[i, 5], pfs[i, 4] + 1)] for i in tr_s if pfs[i, 4] >= 0 and pfs[i, 5] > pfs[i, 4]])
hold_rows = np.concatenate([H1_tr[i, pfs[i, 5] + 20:] for i in tr_s if pfs[i, 5] >= 0])
m_lift2, m_hold2 = lift_rows.mean(0), hold_rows.mean(0)
d_g = make_dir(m_early, m_grasp, [m_lift2, m_hold2])
KAPPA = 0.092 / 0.20          # shoulder travel to touchdown: target / training
print('kappa =', KAPPA)

def phi_of(H, d=d_g, mref=m_grasp): return (H - mref) @ d
phi_tr = phi_of(H1_tr)
gam = {0: np.median(pc_tr[:, 3:13, 1]) - KAPPA, 1: np.median(pc_tr[:, 3:13, 9]) - KAPPA}
print('gamma r0, r1:', gam)
print('\nTRAIN states: phi (5/50/95) and modified shoulder command pre - gamma*phi (5/25/50/75/95), per phase')
for k, sl in tsl.items():
    sel = tr_s if k in ('lift50-90', 'hold150+') else np.arange(100)
    p = phi_tr[sel][:, sl]
    row = f'   {k:10s} phi {np.percentile(p, [5, 50, 95]).round(2)}'
    for r in (0, 1):
        mod = pc_tr[sel][:, sl, 8*r+1] - gam[r] * p
        row += f' | r{r}: orig med {np.median(pc_tr[sel][:, sl, 8*r+1]):+.2f} -> mod {np.percentile(mod, [5, 25, 50, 75, 95]).round(2)}, share<0 {(mod < 0).mean():.2f}, share>1 {(mod > 1).mean():.2f}'
    print(row)

# target states (raw) and exact virtual-shifted target states, early free approach t=0..10
ov_tg = virt_exact(obs_tg[:, :12])
for name, O in (('target raw t0-10', obs_tg[:, :11]), ('target virtual-shift t0-10', ov_tg[:, :11])):
    out = policy_forward(W_orig, O.reshape(-1, 119)); H = out[4]; pc = out[5]; p = phi_of(H)
    row = f'   {name}: phi {np.percentile(p, [5, 50, 95]).round(2)}'
    for r in (0, 1):
        mod = pc[:, 8*r+1] - gam[r] * p
        row += f' | r{r}: orig med {np.median(pc[:, 8*r+1]):+.2f} (5% {np.percentile(pc[:, 8*r+1], 5):+.2f}) -> mod {np.percentile(mod, [5, 25, 50, 75, 95]).round(2)}, share<0 {(mod < 0).mean():.2f}'
    print(row)
# side effects: how much does the direction load on other outputs (it is only subtracted from the shoulder rows), and its size relative to shoulder rows
print('\ncos(d_g, W2 rows):', [(j, round(float(W2o[j] @ d_g / np.linalg.norm(W2o[j]) / np.linalg.norm(d_g)), 2)) for j in (1, 9)], ' |gamma*d| vs |W2 row|:', [round(float(gam[r] * np.linalg.norm(d_g) / np.linalg.norm(W2o[8*r+1])), 2) for r in (0, 1)])
```