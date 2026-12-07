HYPOTHESIS: the cube is about three times heavier in the target environment; its larger table friction slows the finger that pushes it, so it is clamped off-centre and the policy reads that as a sideways reach error and presses the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The battery supports combining the three edits, and the combination behaves as the sum of its parts:

| State group | Original drive | G1+E1+F2 drive |
|---|---|---|
| Episode 6 stall | +0.052 | +0.224 |
| Episode 16 jam | -0.067 | +0.261 |
| Episode 18 jam | -0.145 | -0.013 |
| Frozen states | 0.000 | +0.094 |
| Target holds | +0.059 | +0.107 |

The heavy cube needs 0.058. The approach is unchanged (mean arm change 0.007, no gripper sign flips) and the pre-close phase changes by 0.010. The finger axis stays within 0.992–1.000 of world y in all data, so the midpoint reading is geometrically sound. Unit 125 turns out to mean "gripper closed and lifting" rather than "cube carried": it is +0.99 when closed on nothing and only +0.40 in the stall. So the feed-forward also acts while the policy rises after a missed grasp, which is harmless.

Before saving I will compute the predicted settling heights with the combined edit for normal holds in both environments and for the stall, and the action changes by time window over all 120 recorded episodes, as the stated offline acceptance check. The edit passes if stall equilibrium is above 45 mm, normal holds move by a few millimetres at most, and nothing changes before contact. If it passes I save the tensors and the notes.

```python
WC = make_F2(make_E1(make_G1(W)))
# predicted settling heights
stall = Go[6, 130:430]
rows = []
for nm, Wx in (('original', W), ('F2 only', make_F2(W)), ('G1 only', WG1), ('G1+E1', make_E1(WG1)), ('G1+E1+F2', WC)):
    cs = curve(Wx, stall); ch_tr = curve(Wx, sample(mtr, To, 300)); ch_tg = curve(Wx, sample(mtg, Go, 300))
    rows.append((nm, stable_eq(cs, LOAD_TG), stable_eq(cs, LOAD_TR), stable_eq(ch_tr, LOAD_TR), stable_eq(ch_tg, LOAD_TG), stable_eq(ch_tg, 2 * LOAD_TG - LOAD_TR)))
z0 = (stall[:, 2].mean() - 0.8) * 1000
print('candidate | stall settles at cube z (heavy cube) | (light cube) | train hold shift mm | target hold shift mm | target hold shift if cube were heavier still (load 0.096)')
for r in rows:
    print(f'  {r[0]:10s} | {z0 + r[1]:6.1f} mm | {z0 + r[2]:6.1f} mm | {r[3]:+5.2f} | {r[4]:+5.2f} | {r[5]:+5.2f}')

# action changes by time window on all recorded episodes
for nm, O in (('train (100 eps)', To), ('target (20 eps)', Go)):
    aB = policy_act(W, O.reshape(-1, 60)).reshape(O.shape[0], 500, 8); aN = policy_act(WC, O.reshape(-1, 60)).reshape(O.shape[0], 500, 8)
    dA = np.abs(aN[..., :7] - aB[..., :7]).mean(-1); fl = np.sign(aN[..., 7]) != np.sign(aB[..., 7])
    wins = [(0, 60), (60, 78), (78, 86), (86, 100), (100, 130), (130, 250), (250, 500)]
    print(f'{nm}: mean |d arm a| by window ' + ', '.join(f'{lo}-{hi}: {dA[:, lo:hi].mean():.3f}' for lo, hi in wins))
    print(f'{"":17s}a7 sign flips       ' + ', '.join(f'{lo}-{hi}: {fl[:, lo:hi].mean():.3f}' for lo, hi in wins))
    per_ep = dA[:, 86:].mean(1)
    print(f'{"":17s}episodes with largest post-contact change:', [(int(i), round(float(per_ep[i]), 3)) for i in np.argsort(-per_ep)[:8]])
```