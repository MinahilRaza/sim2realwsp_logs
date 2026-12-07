HYPOTHESIS: The target environment's cube sensor reads the cube position with a constant +1.0 cm bias in x and white Gaussian noise of 3 mm standard deviation per axis (identical in cube_pos and gripper_to_cube_pos); the bias shifts the grasp about 1 cm off-centre along the finger pads and the noise makes arm and gripper commands jitter, so marginal grasps slip and the cube is dropped after lifting.

All four problem episodes show the same pattern: the cube is lifted, then the finger gap suddenly collapses and the cube falls, with the gripper command still mostly "close". In episodes 0 and 10 the finger gap while holding was only about 1.6 cm, far less than the 4 cm cube, which means the fingers were pinching an edge or corner instead of the full faces; in 11 and 18 it was a full-width grip that slid out. Arm commands are saturated at 1.0 during holding, and the gripper command flips sign from step to step, which is what a noisy input would cause. What I have not yet shown is that the +1 cm is a sensor error and not a physically displaced cube, and that it persists near the cube. The reward gives a direct test, because it is computed from the true gripper-to-cube distance: before lifting, the true distance is atanh(1 − 2.25·r + grasp)/10. I will recover the true distance from the rewards, confirm the formula on training data, then regress the gap between true and read squared distance on the reading to estimate the bias vector in the approach phase. A recovered bias near (+10, 0, 0) mm with intercept near |b|² + 3σ² confirms the sensor model; a bias near zero would mean the cube is really displaced.

```python
ot, og = tr['obs'], tg['obs']
rt, rg = tr['rewards'], tg['rewards']

def true_d_from_reward(r):
    # valid when cube not lifted and no grasp bonus: r = (1 - tanh(10 d)) / 2.25
    v = np.clip(1.0 - 2.25 * r, 1e-9, 1 - 1e-9)
    return np.arctanh(v) / 10.0

# reward at step t is computed after the step -> corresponds to obs[t+1]
def collect(o, r, lifted, tmax=110):
    G, D = [], []
    for i in range(o.shape[0]):
        for t in range(0, tmax):
            if lifted[i, t] or r[i, t] >= 1.0 / 2.25 - 1e-6:   # skip lifted or possible grasp-bonus steps
                continue
            G.append(o[i, t + 1, 7:10]); D.append(true_d_from_reward(r[i, t]))
    return np.array(G), np.array(D)

Gt, Dt = collect(ot, rt, tr['is_success'])
Gg, Dg = collect(og, rg, tg['is_success'])
dread_t, dread_g = np.linalg.norm(Gt, axis=1), np.linalg.norm(Gg, axis=1)
print('TRAIN  sanity: n=%d, mean(d_true - d_read)=%.5f, max|diff|=%.5f' % (len(Dt), (Dt - dread_t).mean(), np.abs(Dt - dread_t).max()))
print('TARGET        : n=%d, mean(d_true - d_read)=%.5f, std=%.5f' % (len(Dg), (Dg - dread_g).mean(), (Dg - dread_g).std()))

# regression: d_true^2 - |g|^2 = -2 g . b + c ,  c = E|e|^2 = |b|^2 + 3 sigma^2
def fit_bias(G, D):
    y = D ** 2 - (G ** 2).sum(1)
    X = np.c_[-2 * G, np.ones(len(G))]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    return coef, res.std()
for name, G, D in [('train', Gt, Dt), ('target', Gg, Dg)]:
    coef, s = fit_bias(G, D)
    print('%-6s bias estimate [m] = %s  intercept=%.3e  (-> implied sigma if b known: %.4f)  resid std %.2e' % (
        name, coef[:3], coef[3], np.sqrt(max(coef[3] - (coef[:3] ** 2).sum(), 0) / 3), s))

# same fit restricted to "near" steps (reading distance < 8 cm) and "far" steps
for lo, hi in [(0.0, 0.08), (0.08, 0.2), (0.2, 1.0)]:
    m = (dread_g >= lo) & (dread_g < hi)
    if m.sum() > 50:
        coef, s = fit_bias(Gg[m], Dg[m])
        print('target, read-distance in [%.2f, %.2f): n=%d  bias=%s' % (lo, hi, m.sum(), coef[:3]))

# direct check: with the bias removed, how well does the corrected reading match the true distance?
for b in [np.zeros(3), np.array([0.010, 0, 0])]:
    dc = np.linalg.norm(Gg - b, axis=1)
    print('bias removed %s: mean(d_true - d_corr)=%.5f  rms=%.5f' % (b, (Dg - dc).mean(), np.sqrt(((Dg - dc) ** 2).mean())))

# per-episode closest TRUE approach before lifting vs training (how well does the gripper centre on the cube?)
def min_true(o, r, lifted):
    out = []
    for i in range(o.shape[0]):
        m = ~lifted[i].astype(bool)
        nb = np.maximum(r[i] - 0.25 / 2.25, 0)          # lower bound on reach part if grasp bonus present
        out.append(true_d_from_reward(np.where(r[i] >= 1 / 2.25, nb, r[i])[m]).min())
    return np.array(out)
print('\nmin true distance before/without lift (grasp bonus removed where r>0.444):')
print(' train[0:20]', min_true(ot[:20], rt[:20], tr['is_success'][:20]).round(4))
print(' target     ', min_true(og, rg, tg['is_success']).round(4))
```