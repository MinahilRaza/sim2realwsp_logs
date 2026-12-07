HYPOTHESIS: The target environment's cube sensor reads the cube position with a constant +1.0 cm bias in x and white Gaussian noise of 3 mm per axis (identical in cube_pos and gripper_to_cube_pos); because the policy servoes on the reading, the gripper ends up 1 cm further in +x than intended, the cube sits near the edge of the finger pads, and the noise-driven jitter of arm and gripper commands then shakes these marginal grasps loose.

The reward test confirms a sensor error, not a displaced cube: the formula reproduces the training distances exactly (bias estimate 0), and in the target it gives a bias of (+9.8, −0.5, −0.4) mm, with the mean distance error dropping from −4.6 mm to −0.35 mm once (+10, 0, 0) mm is subtracted from the reading. So the reward follows the true cube and the reading is shifted. Combining this with the previous run, the four drop events all happened at a read offset of about −1.9 cm in x, which is a true offset of about −2.9 cm, close to cube half-width plus pad half-width. I now want to test that "edge of the pad" mechanism across all data: for every training and target episode, compute the true held offset in x (target reading minus 1 cm), the finger gap, and whether the cube was dropped, and see whether drops and narrow-gap grips cluster beyond a common threshold in both environments. I will also compare command jitter while holding (arm action magnitude and step-to-step change, gripper sign flips) between environments to size the noise effect separately. If drops in both environments sit at the same true offset and the target distribution is simply shifted by 1 cm, the bias is the main cause; if jitter is much larger in the target and drops occur at benign offsets, noise matters more.

```python
ot, og = tr['obs'], tg['obs']
at, ag = tr['actions'], tg['actions']
BIAS = np.array([0.010, 0.0, 0.0])

def episode_stats(o, a, lifted, bias):
    rows = []
    for i in range(o.shape[0]):
        L = lifted[i].astype(bool)
        if L.sum() < 5:
            rows.append(dict(ep=i, first_lift=-1, n_lift=int(L.sum()), drops=0, gx_at_lift=np.nan, gx_held=np.nan, gx_min=np.nan,
                             gap_at_lift=np.nan, gap_min=np.nan)); continue
        fl = int(np.argmax(L))
        gx = o[i, :, 7] - bias[0]
        gap = o[i, :, 56] - o[i, :, 57]
        drops = int(((L[:-1]) & (~L[1:])).sum())
        w = slice(fl, min(fl + 15, 500))                      # first 15 steps after lift: smooths sensor noise
        rows.append(dict(ep=i, first_lift=fl, n_lift=int(L.sum()), drops=drops,
                         gx_at_lift=gx[w].mean(), gx_held=gx[L].mean(), gx_min=np.percentile(gx[L], 5),
                         gap_at_lift=gap[w].mean(), gap_min=gap[L].min()))
    return pd.DataFrame(rows)

st = episode_stats(ot, at, tr['is_success'], np.zeros(3)); st['succ'] = tr['success'].astype(int)
sg = episode_stats(og, ag, tg['is_success'], BIAS); sg['succ'] = tg['success'].astype(int)

print('TARGET per-episode (true gx = reading - 1 cm):')
print(sg.round(4).to_string(index=False))

print('\nTRAIN: episodes with a drop or a failure or narrow grip (gap_at_lift < 0.035):')
m = (st.drops > 0) | (st.succ == 0) | (st.gap_at_lift < 0.035)
print(st[m].round(4).to_string(index=False))

# distribution of true held offset in x at lift
for name, s in [('train(100)', st), ('train[0:20]', st.iloc[:20]), ('target(20)', sg)]:
    v = s.gx_at_lift.dropna()
    print('%-12s true g2c_x at lift: mean %.4f  std %.4f  min %.4f  max %.4f | frac < -0.02: %.2f | frac < -0.025: %.2f' % (
        name, v.mean(), v.std(), v.min(), v.max(), (v < -0.02).mean(), (v < -0.025).mean()))

# drop / narrow-grip rate binned by true offset at lift, both envs pooled and separately
bins = [-0.05, -0.025, -0.02, -0.015, -0.01, 0.0, 0.03]
for name, s in [('train', st), ('target', sg)]:
    s = s.dropna(subset=['gx_at_lift'])
    c = pd.cut(s.gx_at_lift, bins)
    t = s.groupby(c, observed=False).agg(n=('ep', 'size'), fail=('succ', lambda x: int((1 - x).sum())),
                                         any_drop=('drops', lambda x: int((x > 0).sum())), mean_gap=('gap_at_lift', 'mean'))
    print('\n%s, binned by true g2c_x at lift:' % name); print(t.round(4).to_string())

# command jitter while the cube is lifted
def jitter(o, a, lifted):
    L = lifted.astype(bool); L2 = L[:, 1:] & L[:, :-1]
    da = np.abs(np.diff(a, axis=1))
    return dict(mean_abs_arm=np.abs(a[..., :7])[L].mean(), frac_sat_arm=(np.abs(a[..., :7])[L] >= 0.999).mean(),
                mean_step_change_arm=da[..., :7][L2].mean(), a7_neg=(a[..., 7][L] < 0).mean(),
                a7_signflip=(np.sign(a[:, 1:, 7]) != np.sign(a[:, :-1, 7]))[L2].mean(),
                jvel_rms=np.sqrt((o[..., 31:38][L] ** 2).mean()))
print('\ncommand statistics while lifted:')
print(' train[0:20]', {k: round(float(v), 4) for k, v in jitter(ot[:20], at[:20], tr['is_success'][:20]).items()})
print(' train(100) ', {k: round(float(v), 4) for k, v in jitter(ot, at, tr['is_success']).items()})
print(' target     ', {k: round(float(v), 4) for k, v in jitter(og, ag, tg['is_success']).items()})
```