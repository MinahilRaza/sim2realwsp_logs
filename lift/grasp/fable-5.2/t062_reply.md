HYPOTHESIS: the cube is about three times heavier in the target environment; it does not centre between the closing fingers, so the policy reads the off-centre cube in its closed hand as a sideways reach error and presses the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The tilt-removed policy acts on a tipped cube almost exactly as the original policy acts on the equivalent upright cube (arm actions differ by 0.01–0.08 on average across the eight frozen states). So removing the two tilt columns makes the policy treat a cube lying on another face as the ordinary cube it physically is, and what follows is the policy's own behaviour for "gripper shut, hovering beside an upright cube". I cannot run that forward, but it is no longer an out-of-range dead end. I now have three complementary edits: the finger-midpoint reading (G1) for stalls and jams, the tilt removal (E1) for tipped cubes, and a load feed-forward (F2) for the weight itself. For F2 I want the compensation to act only while the cube is carried, because a constant upward bias would also raise the grasp point by a couple of millimetres during the final descent. I will look for second-layer units that already encode "cube lifted and in hand" against "cube on the table" across all training states, and measure how cleanly they separate the two. A clean unit lets me route the compensation through the policy's own carried-cube feature; if there is none, I will weigh an ungated bias against leaving F2 out.

```python
allTr = To.reshape(-1, 60)
cz = allTr[:, 2] - 0.8; op = opening(allTr)
holding = (cz > 0.030) & (op > 25) & (op < 65)
on_table = cz < 0.0225
approach_m = on_table & (op > 70)
closed_table = on_table & (op <= 70)
print('n holding', holding.sum(), 'n on table', on_table.sum(), '(approach/open', approach_m.sum(), ', gripper closing or closed with cube on table', closed_table.sum(), ')')
x_, pre0_, h0_, pre1_, h1_, out_ = policy_forward(W, allTr)
def separation(H):
    mh = H[holding].mean(0); mt = H[on_table].mean(0)
    # fraction correctly on the 'hold side' of zero
    sgn = np.sign(mh - mt)
    acc_h = ((H[holding] * sgn) > 0).mean(0); acc_t = ((H[on_table] * sgn) < 0).mean(0)
    return mh, mt, acc_h, acc_t
for nm, H in (('layer-1 (h1)', h1_), ('layer-0 (h0)', h0_)):
    mh, mt, acc_h, acc_t = separation(H)
    score = np.minimum(acc_h, acc_t)
    order = np.argsort(-score)[:10]
    print(f'\n{nm}: best separating units (unit | mean in hold | mean on table | frac of hold states on hold side | frac of table states on table side | 5th pct |h| hold, table)')
    for j in order:
        s = np.sign(mh[j] - mt[j])
        print(f'   unit {j:3d} | {mh[j]:+.3f} | {mt[j]:+.3f} | {acc_h[j]:.4f} | {acc_t[j]:.4f} | hold 5th pct {np.percentile(H[holding][:, j]*s, 5):+.2f}, table 95th pct {np.percentile(H[on_table][:, j]*s, 95):+.2f}; approach mean {H[approach_m][:, j].mean():+.3f}, closed-on-table mean {H[closed_table][:, j].mean():+.3f} | W2 col (a1,a3,a5,a7): {W["W2"][[1,3,5,7], j].round(3) if nm.startswith("layer-1") else ""}')
```