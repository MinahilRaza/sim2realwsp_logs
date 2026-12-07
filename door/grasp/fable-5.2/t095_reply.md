HYPOTHESIS: The target gripper is weak (fingers stall under contact load and cannot hold against the handle), so finger 0 cannot open against handle contact while the policy keeps pushing (eps 5, 14), and in the hold the handle pushes finger 0 to its limit while finger 1 closes on nothing, which the policy reads as a closed gripper and answers with a weak pull (ep 1).

Run 94 shows the gates have wide margins. In lagging, non-pinned target states the finger-0 speed is bimodal: 468 of 571 states are below 0.005 m/s and 35 are above 0.046, with only 3 in between. Moving the veto anywhere from 0.02 to 0.04 m/s changes the relief states in successes only from 26 to 29 and leaves the failures at 507. Moving the lag threshold from 2.5 to 4.5 mm keeps 490-516 jam states, while healthy training entries have a 99% lag quantile of 2.97 mm. The four replaced units are the least important ones in their layers, and the pinned-state injection matches the network's own original-minus-reread shift (cosine 0.986).

One piece of physical evidence would make the relief direction more convincing. In ep5 the stalled finger position seems to follow the sideways handle offset (f0 minus y of about 10 mm at several times), which would mean the fingertip is stuck by friction at one spot on the handle's front face while the gripper body shifts. This run tests that with a regression of finger position on sideways offset inside the jams. A slope near 1 with a tight fit would confirm static friction under the arm's push, which is exactly what a depth retreat removes. The run also re-checks that the saved files equal Q3.

```python
import numpy as np, hashlib, os
# stick test: inside a jam, does finger-0 position follow the sideways handle offset one-to-one (tip stuck at one spot of the handle face)?
def stick(nm, obs, hl, e, t0, t1):
    f = obs[e, t0:t1, 60] * 1000; y = hl[e, t0:t1, 1]; x = hl[e, t0:t1, 0]
    b, a = np.polyfit(y, f, 1)
    r = np.corrcoef(y, f)[0, 1]
    print('  %s ep %d steps %d-%d: f0 range %.1f-%.1f mm, sideways offset y range %.1f-%.1f mm, depth x range %.1f-%.1f mm | f0 = %.2f*y + %.1f, corr %.3f | tip position on handle (f0 - y): mean %.1f sd %.2f mm (sd of f0 alone %.2f)'
          % (nm, e, t0, t1, f.min(), f.max(), y.min(), y.max(), x.min(), x.max(), b, a, r, (f - y).mean(), (f - y).std(), f.std()))
print('stick test in frictional jams:')
stick('target', otg, hl_tg, 5, 60, 500)
stick('target', otg, hl_tg, 5, 60, 250)
stick('target', otg, hl_tg, 5, 250, 500)
stick('target', otg, hl_tg, 14, 56, 108)
stick('train', otr, hl_tr, 11, 56, 80)
# where does the finger clear the handle edge? tip position on handle (f0 - y) at the moment a stalled finger frees itself (speed jumps above 0.03 after >= 5 stalled steps)
print('release points: tip position on handle (f0 - y) when a stalled finger frees itself')
for nm, obs, hl in [('target', otg, hl_tg), ('train', otr, hl_tr)]:
    v = obs[:, :, 62]; lag = -(obs[:, :, 60] + obs[:, :, 61])
    for e in range(obs.shape[0]):
        for t in range(40, 499):
            if v[e, t] > 0.03 and (np.abs(v[e, t - 5:t]) < 0.015).all() and (lag[e, t - 5:t] > 0.0035).all() and abs(obs[e, t, 13]) < 0.6 and obs[e, t, 6] < 0.02:
                print('   %s ep %2d t %3d: f0 %.1f mm, y %.1f mm, f0 - y = %.1f mm, depth x %.1f mm, z %.1f mm' % (nm, e, t, obs[e, t, 60] * 1000, hl[e, t, 1], obs[e, t, 60] * 1000 - hl[e, t, 1], hl[e, t, 0], hl[e, t, 2]))
                break
# integrity of the submitted edit
cw = current_weights()
print('\nsubmitted edit equals Q3:', all(np.array_equal(cw[n], WQ3[n]) for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']),
      '| shapes ok:', all(cw[n].shape == tuple(SHAPES[n]) for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']) if isinstance(SHAPES, dict) else 'n/a',
      '| finite:', all(np.isfinite(cw[n]).all() for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']))
print('files:', {f: hashlib.md5(np.load(os.path.join('/work/edited', f)).tobytes()).hexdigest()[:8] for f in sorted(os.listdir('/work/edited'))})
print('best_4 identical:', all(np.array_equal(np.load(os.path.join('/work/edited', f)), np.load(os.path.join('/work/best_4', f))) for f in os.listdir('/work/edited')))
```