HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge); the lift itself is partly triggered by finger closing speed, so in some target episodes the reversal also comes late and the hand pushes into the carton.

That screen was badly ranked: the consistency score was tied at zero for almost every unit, so the list is mostly units that flip at the reversal itself (129, 130, 53, 237) and are not descent-progress units. Only unit 234 shows a gradual mean ramp across the descent (-0.94 at 30 steps before, -0.41 at 18, +0.27 at 6). I will redo the ranking by the mean change in activation between the early approach (26-35 steps before reversal) and the mid descent (10-18 steps before), and print the across-episode spread at 18 steps so I can see whether any unit switches at a consistent point of the descent. If none does, a descent-shaped offset cannot be built cleanly from existing units and I will stay with the constant approach offset.

```python
iE = [1, 2, 3]     # k = 35, 30, 26
iM = [5, 6, 7]     # k = 18, 14, 10
dE = prof[:, iE].mean(1); dM = prof[:, iM].mean(1)          # [n_eps, 256]
dmean = (dM - dE).mean(0); sg2 = np.sign(dmean)
ordq = np.argsort(-np.abs(dmean))
print('units ranked by mean activation change early approach (k=26-35) -> mid descent (k=10-18); signed so that mid descent = +')
print('unit sgn | mean signed act at k=', ks_prof, '| share of episodes switched (>0) at k=22, 18, 14, 10 | early-approach share >0 | hold latecarry post | W2[7,u]')
for u in ordq[:16]:
    pm = (prof[:, :, u]*sg2[u]).mean(0)
    sw = [((prof[:, j, u]*sg2[u]) > 0).mean() for j in [4, 5, 6, 7]]
    print('%4d %+d | ' % (u, sg2[u]) + ' '.join('%+.2f' % x for x in pm) + ' | ' + ' '.join('%.2f' % x for x in sw) + ' | %.2f | %+.2f %+.2f %+.2f | %+.3f'
          % (((prof[:, [0, 1, 2], u]*sg2[u]) > 0).mean(), (S_eh[:, u]*sg2[u]).mean(), (S_late_[:, u]*sg2[u]).mean(), (S_post[:, u]*sg2[u]).mean(), w7row[u]))
# how much of the policy's own closing ramp (g at k=10 minus g at k=30) do these units carry in the gripper readout?
contrib = ((dM - dE)*w7row).mean(0)
print('mean rise of the closing drive between k=26-35 and k=10-18 over all units: %.2f ; top contributors:' % contrib.sum())
for u in np.argsort(-np.abs(contrib))[:12]:
    print('   unit %3d  contribution %+.3f  (W2[7,u] %+.3f, activation change %+.2f)' % (u, contrib[u], w7row[u], dmean[u]))
```