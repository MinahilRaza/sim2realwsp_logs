HYPOTHESIS: The target environment corrupts the carton-position observation with a constant bias of about (+1.5, +1.5, 0) cm in world x and y plus white noise of std ≈ 3 mm per axis per step. milk_to_eef_pos is likely corrupted the same way. The policy aims its reach and grasp about 2 cm off the real carton, which produces failed or late grasps.

The carton is static during the first 40 steps. In training, milk_pos is perfectly constant (std 0 in x and y). In target it fluctuates with std ≈ 3 mm on every axis around a mean offset of (+0.0149, +0.0150, −0.0003) m. The offset is consistent across all 20 seeds, which looks like sensor bias plus noise, not a physical change. I still need to rule out that the carton is really placed 1.5 cm away. The shaped reward helps here because it is computed from the true state: when not grasped, r = 0.1(1 − tanh(10d)), so the true grip-to-carton distance d can be recovered from the reward. I will compare it with the distance implied by the observed milk_pos and eef_pos. In training they should match. In target, a bias in the observation (rather than a real shift) shows as a mismatch, and fitting a static true carton position to the recovered d values gives the real offset. A fitted offset near (0.015, 0.015) relative to the observed mean, with the true position equal to the training position, would confirm a sensor bias.

```python
from scipy.optimize import least_squares
def true_d_from_reward(r):
    v = 1 - r/0.1
    v = np.clip(v, -0.999999, 0.999999)
    return np.arctanh(v)/10
def analyze(o, rew, ph, e, label):
    # use steps before any grasp and before carton moves; reward after step t -> state at obs t+1
    gfirst = np.where(ph[:,1])[0]; g0 = gfirst[0] if len(gfirst) else 499
    T = min(g0, 60)
    t = np.arange(0, T-1)
    r = rew[t]
    ok = (r < 0.0999) & (r > 1e-6)
    d_true = true_d_from_reward(r[ok])
    eef = o[t[ok]+1, 49:52]; milk_obs = o[t[ok]+1, 7:10]
    d_obs = np.linalg.norm(milk_obs-eef, axis=1)
    res = least_squares(lambda p: np.linalg.norm(p-eef,axis=1)-d_true, milk_obs.mean(0))
    return d_true, d_obs, res.x, milk_obs.mean(0)
for e in range(6):
    s = seeds[e]
    dt, do, p_tr, m_tr = analyze(tr['obs'][s], tr['rewards'][s], tr['phases'][s], s, 'tr')
    dtg, dog, p_tg, m_tg = analyze(tgo[e], tg['rewards'][e], tg['phases'][e], s, 'tg')
    print(s, 'train |dtrue-dobs| max', np.abs(dt-do).max().round(5), 'fit', p_tr, 'obs', m_tr)
    print('   target |dtrue-dobs| mean', np.abs(dtg-dog).mean().round(4), 'fit true', p_tg, 'obs mean', m_tg, 'obs-true', m_tg-p_tg, 'train true', tro[e,0,7:10])
```