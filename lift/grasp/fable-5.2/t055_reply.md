HYPOTHESIS: the cube is about three times heavier in the target environment, so it no longer slides to the middle of the closing fingers and no longer shakes loose; the cube then stays about 10 mm off-centre in y in the hand, and the policy's sideways-reach reflex (which includes a forward-down shoulder component on joint 1) pushes the hand down while it tries to lift, giving the stall and jams; separately, the extra weight loads the arm in every hold.

The last run isolates the mechanism of the stall and jams. The hold height is set mostly through the joint-angle readings (shifting the cube and gripper height readings by 10 mm moves the drive by only 0.05, against 0.2 for a real 10 mm). But the gripper-to-cube y reading is a strong vertical driver once the gripper is closed. Setting it from about +10 mm to zero raises the vertical drive by +0.13 in the episode 6 stall, +0.17 in the episode 16 jam and +0.10 in the episode 18 jam – several times the entire extra load (0.038). In normal holds the offset is near zero, so the effect is dormant. The coupling comes through joint 1 (+0.118 per +5 mm), which is saturated and therefore invisible during the approach. Before designing an edit I want two checks on recorded data. First, that in matched pairs the in-hand y offset really persists in the target but decays in training (the centring claim), including how each finger sits. Second, how wide the in-hand y offset distribution is in normal holds of both environments, since that determines the side effects of removing the joint-1 response.

```python
print('in-hand y offset (g2c y, mm) and finger positions (mm) after closure, matched episodes; t = 95, 105, 120, 150, 250, 400')
tt = [95, 105, 120, 150, 250, 400]
for i in range(20):
    s_tr = ' '.join(f'{To[i,t,8]*1000:+6.1f}' for t in tt); s_tg = ' '.join(f'{Go[i,t,8]*1000:+6.1f}' for t in tt)
    f_tr = f'{To[i,120,56]*1000:5.1f}/{-To[i,120,57]*1000:5.1f}'; f_tg = f'{Go[i,120,56]*1000:5.1f}/{-Go[i,120,57]*1000:5.1f}'
    print(f' ep{i:2d} train gy: {s_tr} fingers@120 {f_tr} lifted@120 {int(Ts[i,120])} | target gy: {s_tg} fingers@120 {f_tg} lifted@120 {int(Gs[i,120])}')

# relation between finger asymmetry and g2c y (site-frame x ~ world y)
hold_all_tr = To[:, :-1][mtr]; hold_all_tg = Go[:, :-1][mtg]
for nm, H in (('train', hold_all_tr), ('target', hold_all_tg)):
    asym = (H[:, 56] + H[:, 57]) / 2 * 1000      # finger midpoint offset from the grip centre
    gy = H[:, 8] * 1000
    print(f'{nm} holds: g2c y mean {gy.mean():+.2f} sd {gy.std():.2f} | pct |gy|>5mm {np.mean(np.abs(gy)>5)*100:.1f}% |gy|>8mm {np.mean(np.abs(gy)>8)*100:.1f}% | quantiles 1/5/50/95/99: {np.percentile(gy,[1,5,50,95,99]).round(1)} | corr(gy, finger asym) {np.corrcoef(gy, asym)[0,1]:+.2f}, asym sd {asym.std():.2f}')

# first 30 steps after first closure (cube still on or near the table): how fast does |gy| shrink in each environment?
def gy_after_close(O, A, S):
    out = []
    for i in range(O.shape[0]):
        op = opening(O[i]); tc = np.argmax(op < 70)
        if op[tc] >= 70: continue
        out.append([O[i, tc + k, 8] * 1000 for k in (3, 8, 15, 25, 40)])
    return np.array(out)
ga = gy_after_close(To[:20], Ta[:20], Ts[:20]); gb = gy_after_close(Go, Ga, Gs)
print('mean |gy| at 3, 8, 15, 25, 40 steps after the fingers start closing: train(first 20)', np.abs(ga).mean(0).round(1), ' target', np.abs(gb).mean(0).round(1))
print('   same for episodes with gy>6mm at +3 steps: train', np.abs(ga[ga[:, 0] > 6]).mean(0).round(1), 'n', (ga[:, 0] > 6).sum(), ' target', np.abs(gb[gb[:, 0] > 6]).mean(0).round(1), 'n', (gb[:, 0] > 6).sum())
```