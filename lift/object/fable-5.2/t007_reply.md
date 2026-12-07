HYPOTHESIS: The target cube is larger (half side about 2.4-2.5 cm against 2.0-2.2 cm) and probably heavier, and the policy holds it about 1 cm lower than in training, so in some episodes the cube hovers right at the 0.84 m success height instead of clearly above it; a finger collision with the larger cube during descent is a second, rarer failure.

The hold traces change the picture for episodes 10 and 15: the cube is never dropped. It stays firmly in the gripper (the cube position relative to the grip site is constant to within a millimetre) but the arm hovers with the cube centre at 0.837-0.840 m, flickering across the 0.84 m threshold, whereas the same episodes in training hover at 0.850-0.860 m. So the dominant problem is a hover height that is too low, not grip loss. In episode 10 the finger opening is 6.95 cm, which is exactly the diagonal of a 4.9 cm cube, so the cube is grasped corner to corner. I now need to determine why the hover is lower: either the arm carries more load and settles lower under the same policy response, or the policy reads something different (wider fingers, higher cube z relative to the grip site) and commands a lower height. I will compare per-episode hover heights against finger opening and cube size in both environments, and compare the time-averaged arm actions during the hold, since with this controller the mean action needed to stay still is proportional to the load torque. A clear shift in mean hold actions on the lifting joints would confirm a heavier load.

```python
def hold_stats(o, a, s):
    rows = []
    for e in range(o.shape[0]):
        m = np.zeros(500, bool); m[300:] = True
        # held: |g2c| small in window and gripper not fully open
        held = (np.linalg.norm(o[e, 300:, 7:10], axis=1) < 0.03).mean() > 0.9 and (o[e, 300:, 2] > 0.83).mean() > 0.9
        rows.append(dict(ep=e, held=int(held), half=np.median(o[e, 20:40, 2]) - 0.8,
                         cube_z=o[e, 300:, 2].mean(), eef_z=o[e, 300:, 47].mean(), g2c_z=o[e, 300:, 9].mean(),
                         opening=(o[e, 300:, 56] - o[e, 300:, 57]).mean(), frac_lift=s[e, 300:].mean(),
                         **{'a%d' % j: a[e, 300:, j].mean() for j in range(8)},
                         **{'q%d' % j: o[e, 300:, 10 + j].mean() for j in range(7)}))
    return pd.DataFrame(rows)

hs_tr = hold_stats(tr['obs'], tr['actions'], tr['is_success'])
hs_tg = hold_stats(tg['obs'], tg['actions'], tg['is_success'])
pd.set_option('display.width', 250)
cols = ['ep', 'held', 'half', 'cube_z', 'eef_z', 'g2c_z', 'opening', 'frac_lift']
print('TARGET per-episode (steps 300-499):'); print(hs_tg[cols].round(4).to_string(index=False))
print('TRAIN matched 20:'); print(hs_tr[cols][:20].round(4).to_string(index=False))

H_tr = hs_tr[hs_tr.held == 1]; H_tg = hs_tg[hs_tg.held == 1]
print('\nheld episodes: train %d / 100, target %d / 20' % (len(H_tr), len(H_tg)))
print('train  hover: cube_z %.4f +- %.4f  eef_z %.4f +- %.4f  opening %.4f' % (H_tr.cube_z.mean(), H_tr.cube_z.std(), H_tr.eef_z.mean(), H_tr.eef_z.std(), H_tr.opening.mean()))
print('target hover: cube_z %.4f +- %.4f  eef_z %.4f +- %.4f  opening %.4f' % (H_tg.cube_z.mean(), H_tg.cube_z.std(), H_tg.eef_z.mean(), H_tg.eef_z.std(), H_tg.opening.mean()))
print('train corr(eef_z, opening) %.3f  corr(cube_z, opening) %.3f corr(eef_z, half) %.3f corr(eef_z,g2c_z) %.3f' % (np.corrcoef(H_tr.eef_z, H_tr.opening)[0, 1], np.corrcoef(H_tr.cube_z, H_tr.opening)[0, 1], np.corrcoef(H_tr.eef_z, H_tr.half)[0, 1], np.corrcoef(H_tr.eef_z, H_tr.g2c_z)[0, 1]))
print('target corr(eef_z, opening) %.3f corr(cube_z, opening) %.3f corr(eef_z,g2c_z) %.3f' % (np.corrcoef(H_tg.eef_z, H_tg.opening)[0, 1], np.corrcoef(H_tg.cube_z, H_tg.opening)[0, 1], np.corrcoef(H_tg.eef_z, H_tg.g2c_z)[0, 1]))
# linear fit in train of eef_z on opening
p = np.polyfit(H_tr.opening, H_tr.eef_z, 1)
print('train fit eef_z = %.3f * opening + %.4f ; predicts for target openings mean %.4f (actual %.4f)' % (p[0], p[1], np.polyval(p, H_tg.opening).mean(), H_tg.eef_z.mean()))

print('\nmean hold actions (steps 300-499), held episodes:')
print('train :', H_tr[['a%d' % j for j in range(8)]].mean().values.round(3))
print('target:', H_tg[['a%d' % j for j in range(8)]].mean().values.round(3))
print('diff  :', (H_tg[['a%d' % j for j in range(8)]].mean().values - H_tr[['a%d' % j for j in range(8)]].mean().values).round(3))
print('train std over eps:', H_tr[['a%d' % j for j in range(8)]].std().values.round(3))
print('mean joint pos train :', H_tr[['q%d' % j for j in range(7)]].mean().values.round(3))
print('mean joint pos target:', H_tg[['q%d' % j for j in range(7)]].mean().values.round(3))
```