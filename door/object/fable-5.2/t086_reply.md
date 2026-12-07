HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 85 confirmed the suspicion: of the 11,750 states behind the `A_v4` average, 7,280 (62%) are hold-phase states with the door already open, against 1,724 turn states and 1,169 pull states. So the joint-injection matrix is most accurate where accuracy matters least, which explains why the hold shift is exactly -45 mm while the turn shift is only about -37 mm.

I will now build one principled alternative and compare it with V4: the same construction, but with the four task phases (approach, turn, pull, hold) given equal total weight (call it V8), plus the extreme with hold excluded (V9) as a sensitivity check. For each I compute the realised hand displacement by phase on all 94 successful training trajectories, using the exact forward kinematics and the shift the edit itself estimates. What I want from V8 is an approach/crossing shift that stays at -45 mm (crossing clearance is tight, so it must not grow), a turn shift closer to -45 mm, and pull/hold still within a few millimetres. If V8 does not improve the turn without hurting the approach, I keep V4.

```python
q_s = O_s[:, 13]
near_s = (d_s < 0.10).astype(float)
A_chk, G_chk = build_A(near_s * np.cos(q_s) ** 2, near_s * np.sin(q_s) ** 2)
print('reconstruction of A_v4 from weights: max abs diff', float(np.abs(A_chk - A_v4).max()), '| G diff', float(np.abs(G_chk - G_V4).max()))

ph_s = np.where(h_s >= 0.3, 3, np.where(h_s >= 0.05, 2, np.where(q_s >= 0.1, 1, 0)))
cnt = np.array([((ph_s == k) & (near_s > 0)).sum() for k in range(4)])
print('near-handle state counts per phase (approach, turn, pull, hold):', cnt)
bal = near_s / cnt[ph_s]                       # each phase gets the same total weight
pre = near_s * (ph_s < 3)                      # hold excluded
A_v8, G_V8 = build_A(bal * np.cos(q_s) ** 2, bal * np.sin(q_s) ** 2)
A_v9, G_V9 = build_A(pre * np.cos(q_s) ** 2, pre * np.sin(q_s) ** 2)
print('max |A_v8 - A_v4|', float(np.abs(A_v8 - A_v4).max()), ' max |A_v9 - A_v4|', float(np.abs(A_v9 - A_v4).max()), ' scale of A_v4', float(np.abs(A_v4).max()))

# realised displacement on all successful training states (O_big = 94 episodes x 500)
OB = O_big
dlt = OB @ L4.T + c4                            # shift the edit estimates (metres, world)
qB = OB[:, 13]; hB = OB[:, 6]; dB = d_big
tB = np.tile(np.arange(500), OB.shape[0] // 500)
lB = l_big                                      # lever direction (world)
# door normal and third axis: from handle_frames convention (columns of Rz@Ry)
v0 = OB[:, 3:6] - OB[:, 0:3]
# build frames per state: psi from the first step of each episode is not available here, so recover normal as z x l normalised in the horizontal plane
up_w = np.array([0, 0, 1.0])
nB = np.cross(np.cross(lB, up_w), lB); 
# normal = horizontal direction perpendicular to lever's horizontal projection
lh = lB.copy(); lh[:, 2] = 0; lh /= np.linalg.norm(lh, axis=1, keepdims=True) + 1e-12
nB = np.c_[-lh[:, 1], lh[:, 0], np.zeros(len(lh))]           # door normal (sign checked below)
uB = np.cross(lB, nB)
print('exact target shift check: |dlt + 0.045*l| mean mm', float(np.linalg.norm(dlt + 0.045 * lB, axis=1)[dB < 0.1].mean() * 1e3))
phases = {'approach d<0.10,|q|<0.1,h<.05': (dB < 0.10) & (np.abs(qB) < 0.1) & (hB < 0.05) & (tB < 90),
          'q 0.10-0.30': (qB >= 0.1) & (qB < 0.3) & (hB < 0.05), 'q 0.30-0.50': (qB >= 0.3) & (qB < 0.5) & (hB < 0.05), 'q 0.50-0.70': (qB >= 0.5) & (qB < 0.7) & (hB < 0.05),
          'q 0.70-0.90': (qB >= 0.7) & (qB < 0.9) & (hB < 0.05), 'q 0.90-1.13': (qB >= 0.9) & (qB < 1.13) & (hB < 0.05), 'release q>1.13,h<.05': (qB >= 1.13) & (hB < 0.05),
          'pull .05<h<.3': (hB >= 0.05) & (hB < 0.3), 'hold h>.3': hB >= 0.3}
res = {}
for nm, Aq_ in (('V4', A_v4), ('V8 balanced', A_v8), ('V9 no hold', A_v9)):
    dp_, ang_ = realised(Aq_, OB, dlt)
    res[nm] = (dp_, ang_)
rows = []
for pn, mk in phases.items():
    r = dict(phase=pn, n=int(mk.sum()))
    for nm in res:
        dp_, ang_ = res[nm]
        r[nm + ' along'] = (dp_[mk] * lB[mk]).sum(1).mean() * 1e3
        r[nm + ' norm'] = (dp_[mk] * nB[mk]).sum(1).mean() * 1e3
        r[nm + ' up'] = (dp_[mk] * uB[mk]).sum(1).mean() * 1e3
        r[nm + ' rot'] = np.degrees(ang_[mk]).mean()
    rows.append(r)
pd.set_option('display.width', 250)
print(pd.DataFrame(rows).round(1).to_string())
```