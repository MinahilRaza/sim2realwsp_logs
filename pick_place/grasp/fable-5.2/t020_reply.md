HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the gripper read-out must start closing about 12–14 steps before the lift (not 4–6) and command the release about 12 steps earlier, and it does neither for far cartons or at the compartment.

The opening sensitivity test shows the existing width regulator is weak and spread over many units: narrowing the fingers from 80 to 60 mm lowers the gripper output by about 1.0 on average (0.05 per mm, with a spread of 0.4), so an added closing drive of size d lowers the settling width by roughly 20 mm per unit of d. The carry-progress feature tracks the carton's height and y position during the carry (R² 0.72), so it is a genuine "how far along the carry" signal. For the grasp side I now want a closing drive that is strongest where it is missing (far cartons, where the output stays at −1.1 to −0.3 until the firm close) and mild where the policy already pre-closes. I will look at the time course of the approach-progress candidate units relative to lift onset, separately for near, middle and far cartons in training, to pick units that switch on about 12–18 steps before the lift for all positions, and to see whether any are specific to far cartons.

```python
grp = {'near': [e for e in sel_eps if O_tr[e, 0, 7] < 0.062], 'mid': [e for e in sel_eps if 0.062 <= O_tr[e, 0, 7] < 0.146], 'far': [e for e in sel_eps if O_tr[e, 0, 7] >= 0.146]}
print({k: len(v) for k, v in grp.items()})
offs_l = np.array([-40, -30, -24, -20, -16, -12, -8, -4, 0, 4, 8])
def prof(vals, eps, tev, offs):
    out = []
    for e in eps:
        out.append([vals[e, tev[e] + k] if 0 <= tev[e] + k < 500 else np.nan for k in offs])
    return np.nanmean(np.array(out), 0)

print('offsets relative to lift onset:', offs_l)
for nm, eps in grp.items():
    print(f'{nm:5s} a7 pre      :', np.round(prof(Z_tr[:, :, 7], eps, tl_tr, offs_l), 2))
    print(f'{nm:5s} opening mm  :', np.round(prof(finger_width(O_tr) * 1000, eps, tl_tr, offs_l), 1))
    print(f'{nm:5s} relz cm     :', np.round(prof(O_tr[:, :, 2] * 100, eps, tl_tr, offs_l), 1))
    print(f'{nm:5s} eef z-0.8 cm:', np.round(prof((O_tr[:, :, 51] - 0.8) * 100, eps, tl_tr, offs_l), 1))
cands = [34, 20, 179, 219, 51, 216, 8, 240, 155, 253, 249, 183, 62, 117, 238, 110, 248, 39, 35, 255, 156, 141, 250, 15, 208, 144]
print('\nunit profiles (mean h1) relative to lift onset, near / mid / far')
for u in cands:
    print(f'unit {u:3d} w7 {w7[u]:+.3f}')
    for nm, eps in grp.items():
        print(f'     {nm:5s}', np.round(prof(H1_tr[:, :, u], eps, tl_tr, offs_l), 2))
```