HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the grip arrives about 7 steps late and the release about 13 steps late relative to the arm's schedule, which breaks the grasp and the placement.

The corrected replay gives clean reference numbers: original weights with the training gripper model reproduce training timing (grip delay 0, release delay 0), and with the target gripper model the grip is a median 7 steps late (3 to 12), the opening at lift onset is 15.5 mm above the carton width (90th percentile 24), and the release is 13.3 steps late (11 to 16). The two candidate features produce the context offsets I wanted: the approach feature adds about +0.5 before the firm close and +1.1 in the hold while subtracting 0.45 in the far approach; the release feature is neutral through approach and hold and gives −0.63 in mid carry and −1.43 just before release. Before choosing strengths I need to know how much release shift is actually wanted, because an anticipated release will also drop the carton earlier in the training environment. I will look at where the carton is when released and where it lands, in training and in the target successes and failures, and how fast the carton travels during the carry, to see how many steps of anticipation centre the target landing inside the compartment and how much tolerance there is.

```python
cx = (-0.095, 0.10); cy = (0.035, 0.28)
# training: carton position at reference release step, landing position (final), carry velocity before release
rows = []
for e, r0 in REF.items():
    t = r0['t_rel']
    p_rel = O_tr[e, t, 7:10]; p_fin = O_tr[e, 499, 7:10]
    vel = (O_tr[e, t, 7:10] - O_tr[e, t - 4, 7:10]) / 4
    rows.append(dict(ep=e, t_rel=t, xr=p_rel[0], yr=p_rel[1], zr=p_rel[2], xf=p_fin[0], yf=p_fin[1], vx=vel[0], vy=vel[1], vz=vel[2]))
L = pd.DataFrame(rows)
print('TRAIN (n=%d): carton at release  x %.3f+-%.3f  y %.3f+-%.3f  z %.3f+-%.3f' % (len(L), L.xr.mean(), L.xr.std(), L.yr.mean(), L.yr.std(), L.zr.mean(), L.zr.std()))
print('       landing (final)         x %.3f+-%.3f [%.3f,%.3f]  y %.3f+-%.3f [%.3f,%.3f]' % (L.xf.mean(), L.xf.std(), L.xf.min(), L.xf.max(), L.yf.mean(), L.yf.std(), L.yf.min(), L.yf.max()))
print('       carry velocity at release (mm/step): vx %.1f+-%.1f  vy %.1f+-%.1f  vz %.1f+-%.1f' % (L.vx.mean()*1000, L.vx.std()*1000, L.vy.mean()*1000, L.vy.std()*1000, L.vz.mean()*1000, L.vz.std()*1000))
print('       landing minus release position: dx %.3f+-%.3f  dy %.3f+-%.3f' % ((L.xf - L.xr).mean(), (L.xf - L.xr).std(), (L.yf - L.yr).mean(), (L.yf - L.yr).std()))
print('       compartment x', cx, 'y', cy, ' centre (0.003, 0.158)')

# carton position along the carry at k steps before the reference release (training)
for k in [0, 4, 8, 12, 16, 20]:
    pts = np.array([O_tr[e, r0['t_rel'] - k, 7:10] for e, r0 in REF.items()])
    inside = ((pts[:, 0] > cx[0]) & (pts[:, 0] < cx[1]) & (pts[:, 1] > cy[0]) & (pts[:, 1] < cy[1])).mean()
    print(f'  train carton {k:2d} steps before release: x {pts[:,0].mean():+.3f}+-{pts[:,0].std():.3f}  y {pts[:,1].mean():+.3f}+-{pts[:,1].std():.3f}  z {pts[:,2].mean():.3f}   share over compartment {inside:.2f}')

# target: episodes that lifted: carton at actual release (fingers start to move), landing
print('\nTARGET episodes that lifted: seed | open cmd | release step (p* passes) | carton at open cmd | carton at release | final carton | success')
for j in np.where(gl)[0]:
    pst = sim_integrator(A_tg[j, :, 7], 0.06)
    held = finger_width(O_tg[j, to_tg[j]]) / 2
    k = np.where(pst[to_tg[j]:] > held)[0]; trl = to_tg[j] + k[0]
    a = O_tg[j, to_tg[j], 7:10]; b = O_tg[j, trl, 7:10]; c = O_tg[j, 499, 7:10]
    print(f'  {seeds_t[j]:2d} | {to_tg[j]:3d} | {trl:3d} | ({a[0]:+.3f},{a[1]:+.3f},{a[2]:.3f}) | ({b[0]:+.3f},{b[1]:+.3f},{b[2]:.3f}) | ({c[0]:+.3f},{c[1]:+.3f},{c[2]:.3f}) | {"S" if tg["success"][j] else "F"}')
```