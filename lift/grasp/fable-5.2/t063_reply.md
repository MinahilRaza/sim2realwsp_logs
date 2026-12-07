HYPOTHESIS: the cube is about three times heavier in the target environment; it does not centre between the closing fingers, so the policy reads the off-centre cube in its closed hand as a sideways reach error and presses the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The second layer has a clean "gripper closed on the cube" feature. Unit 125 is +0.99 in holds (5th percentile +0.97) and -0.98 during the open-gripper approach, and its existing output weight already drives lifting (-0.132 on joint 1). Unit 191 behaves similarly. With the cube on the table and the gripper closing they sit in between (+0.33), which is acceptable for a compensation that should switch on as the hand takes the weight. I will now assemble the three edits in memory and run the full offline battery before saving anything:

- **G1:** finger-midpoint reading (two finger columns and the bias of the first layer).
- **E1:** tilt columns of the first layer set to zero.
- **F2:** load feed-forward of (-0.050, +0.026, +0.023) on joints 1, 3 and 5, routed through unit 125 so it is zero when the unit reads "open" and full when it reads "holding".

The checks are: unit 125's value in every state class (including target holds, stall, jams, closed-on-nothing and frozen states); the gripper's finger axis staying aligned with world y across all data (G1 relies on it); and the vertical drive and action changes for each edit alone and combined across all state groups.

```python
# 1) finger axis direction across all data (site frame x-axis in world)
Rall = quat_to_R(allO[:, 52:56]); ax = Rall[:, :, 0]
closedm = opening(allO) < 70
print('finger axis (site x) world components over all states: y mean %.3f min %.3f | x mean %+.3f sd %.3f | z mean %+.3f sd %.3f' % (ax[:, 1].mean(), ax[:, 1].min(), ax[:, 0].mean(), ax[:, 0].std(), ax[:, 2].mean(), ax[:, 2].std()))
print('   closed-gripper states only: y min %.3f, 1st pct %.3f' % (ax[closedm, 1].min(), np.percentile(ax[closedm, 1], 1)))

def make_E1(Wb):
    Wn = {k: v.copy() for k, v in Wb.items()}; Wn['W0'][:, 3:5] = 0.0; return Wn
C_LOAD = {1: -0.050, 3: +0.026, 5: +0.023}
def make_F2(Wb, m=1.0, unit=125):
    Wn = {k: v.copy() for k, v in Wb.items()}
    for i, c in C_LOAD.items():
        Wn['W2'][i, unit] += m * c / 2; Wn['b2'][i] += m * c / 2
    return Wn

cands = {'original': W, 'F1 (a1 row projection)': WF1, 'G1': WG1, 'E1': make_E1(W), 'F2': make_F2(W), 'G1+E1': make_E1(WG1), 'G1+E1+F2': make_F2(make_E1(WG1))}

# 2) unit 125 by state class, original and with G1+E1
frozen_states = np.concatenate([(To if e == 'train' else Go)[i, 460:500] for e, i in frozen])
natural_closed = allTr[nat]
classes = dict(grp); classes['frozen (8 eps)'] = frozen_states; classes['closed on nothing (natural)'] = natural_closed
print('\nunit 125 mean (5th..95th pct) by class: original | with G1+E1')
for gn, O in classes.items():
    h_o = policy_forward(W, O)[4][:, 125]; h_e = policy_forward(cands['G1+E1'], O)[4][:, 125]
    print(f'  {gn:28s}: {h_o.mean():+.3f} ({np.percentile(h_o,5):+.2f}..{np.percentile(h_o,95):+.2f}) | {h_e.mean():+.3f} ({np.percentile(h_e,5):+.2f}..{np.percentile(h_e,95):+.2f})')

# 3) drives and action changes for each candidate
print('\nvertical drive by group and candidate (load to carry: 0.020 training cube, 0.058 target cube)')
print(f'{"group":28s} ' + ' '.join(f'{k[:12]:>12s}' for k in cands))
for gn, O in classes.items():
    print(f'{gn:28s} ' + ' '.join(f'{drive_and_grip(Wc, O)[0].mean():+12.3f}' for Wc in cands.values()))
print('\nmean |change in arm action| vs original (and a7 sign flips) by group')
for gn, O in classes.items():
    a_b = policy_act(W, O)
    print(f'{gn:28s} ' + ' '.join(f'{np.abs(policy_act(Wc, O)[:,:7]-a_b[:,:7]).mean():6.3f}/{np.mean(np.sign(policy_act(Wc, O)[:,7])!=np.sign(a_b[:,7])):5.3f}' for k, Wc in cands.items() if k != 'original'))
```