HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the gripper read-out must lead by about 16 steps at the grasp and 14 at the release; the close vote supplies the grasp lead safely, and the release vote needs units that rest at the same level for all carton positions.

The close vote alone behaves well on the real target approaches: with α = 0.75 the fingers reach the carton width between 7 steps before and 9 steps after lift onset in almost all episodes (training reference: median +1, range −3 to +3; original weights in target: +5 median with 8 episodes later than +5), the hand is already at or within about 1 cm of grasp depth when they get there (relz at reach 2.8–6.1 cm), and the opening stays at least 5 mm above the carton width while the hand is still high. The approach profiles also explain the release-vote problem: its resting level in the approach is about −0.9 for far cartons but only −0.4 to −0.7 for near ones, in both environments, so zeroing it on the average leaves a +0.8 closing drive for far cartons at β = 2.8. I will now tighten the release-vote rule: keep only units that are firmly in their "hold" state (sign-aligned level below −0.5) in the approach, pre-close and hold windows for near, middle and far cartons separately, and flipped in the pre-release window, then check the resulting vote's levels by carton position in both environments.

```python
xg_ep = {e: ('near' if O_tr[e, 0, 7] < 0.062 else 'mid' if O_tr[e, 0, 7] < 0.146 else 'far') for e in REF}
def kmean(name, g):
    idx = [(e, t) for (e, t) in K[name] if xg_ep[e] == g]
    return H1_tr[[i[0] for i in idx], [i[1] for i in idx]].mean(0)
MKg = {(k, g): kmean(k, g) for k in K for g in ['near', 'mid', 'far']}

sR = np.sign(MK['K3'] - MK['K2'])                     # release direction per unit
aligned = lambda k, g: MKg[(k, g)] * sR               # sign-aligned level (+ = pre-release state)
ok = np.ones(256, bool)
for g in ['near', 'mid', 'far']:
    for k in ['K0', 'K1', 'K2']:
        ok &= aligned(k, g) < -0.5                    # firmly in 'hold' state for every carton position
    ok &= aligned('K3', g) > 0.3                      # flipped before release for every carton position
U_R2 = np.where(ok)[0]; S_R2 = sR[U_R2]
print(f'strict release-vote units ({len(U_R2)}):', U_R2.tolist())
print(' unit  w7     | aligned level: K0 near/mid/far | K1 | K2 | K3 | K4')
for u in U_R2:
    print(f' {u:4d} {w7[u]:+.3f} | ' + ' | '.join(' '.join(f'{aligned(k, g)[u]:+.2f}' for g in ['near', 'mid', 'far']) for k in K))
vR2_tr = vote(H1_tr, U_R2, S_R2); vR2_tg = vote(H1_tg, U_R2, S_R2)
print('\nstrict release vote, mean per window and carton position (training):')
for k in K:
    vals = {g: np.mean([vR2_tr[e, t] for (e, t) in K[k] if xg_ep[e] == g]) for g in ['near', 'mid', 'far']}
    sds = np.std([vR2_tr[e, t] for (e, t) in K[k]])
    print(f'  {k}: ' + '  '.join(f'{g} {v:+.2f}' for g, v in vals.items()) + f'   std within window {sds:.2f}')
print('  per-step AUC K3 vs K2:', round(auc(np.array([vR2_tr[e, t] for (e, t) in K['K3']]), np.array([vR2_tr[e, t] for (e, t) in K['K2']])), 3))
print('\nstrict release vote in TARGET rollouts along the approach (relative to lift onset', offs_l, '):')
for nm, js in G_tg.items():
    print(f'  {nm:16s}', np.round(prof_tg(vR2_tg, js, offs_l), 2))
# and along the carry in target lifted episodes, relative to the recorded open command
offs_o2 = np.array([-60, -45, -35, -28, -22, -16, -12, -8, -4, 0, 4])
print('strict release vote in TARGET lifted episodes relative to open cmd', offs_o2)
for j in np.where(gl)[0]:
    print(f'  seed {seeds_t[j]:2d} {"S" if tg["success"][j] else "F"}:', np.round([vR2_tg[j, to_tg[j] + k] for k in offs_o2], 2), '  a7:', np.round([Z_tg[j, to_tg[j] + k, 7] for k in offs_o2], 1))
```