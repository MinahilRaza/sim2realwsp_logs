HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the pre-closing fingers do not catch the carton during the descent; the hand is therefore not braked at grasp height, runs on until the palm bumps the carton top, and that stop triggers firm close and lift together with the fingers still too wide; the release also finishes ~13 steps late.

The training-side cost of the constant offset is large and nearly independent of its size: the fast-gripper arrival window falls from 94% to 64% at +0.7 and 51% at +0.9, mostly because fast fingers follow the lowered set point at once and catch the carton near its top edge or arrive too narrow (near cartons: 12% blocked even with the slow gripper). That suggests a second, fundamentally different candidate that acts on what the policy reads. If the policy perceives its finger closing as larger than it is (gripper position input gain above 1) while the approach offset is raised to match, the pre-close schedule becomes compressive: the fingers still start early and pre-position near 62-50 mm, but the catch happens at the policy's own timing and they do not over-close. I will evaluate this input-gain variant in the replay for both gripper speeds against the saved output-only edit, and then look at its side effects, since unlike the output-row edit it also changes what the arm pathway sees.

```python
def edit_qpos_gain(Wd, lam):
    """policy perceives finger closing (0.04 - |q|) multiplied by lam: q1' = 0.04 - lam*(0.04 - q1), q2' = -0.04 + lam*(0.04 + q2). Affine remap of inputs 60, 61 written into W0/b0."""
    Wn = {k: np.array(v, copy=True) for k, v in Wd.items()}
    for j, beta_ in [(60, (1 - lam)*0.04), (61, -(1 - lam)*0.04)]:
        Wn['b0'] = Wn['b0'] + Wd['W0'][:, j]*((lam - 1)*mean_[j] + beta_)/std_[j]
        Wn['W0'][:, j] = Wd['W0'][:, j]*lam
    return Wn
def build2(delta, kappa, lam):
    Wn = build(delta, kappa)
    return edit_qpos_gain(Wn, lam) if lam != 1.0 else Wn
# sanity: forward pass equivalence with explicitly transformed observations
o_ = trD['obs'][3, 40:60].copy(); lam_ = 2.0; o2 = o_.copy(); o2[:, 60] = 0.04 - lam_*(0.04 - o_[:, 60]); o2[:, 61] = -0.04 + lam_*(0.04 + o_[:, 61])
print('affine remap check (max abs diff of outputs):', np.abs(pre_out(edit_qpos_gain(W0d, lam_), o_) - pre_out(W0d, o2)).max(), '| normalised qpos range in data: %.2f..%.2f, clip_obs %.1f' % (normalize(trD['obs'].reshape(-1, 64))[:, 60].min(), normalize(trD['obs'].reshape(-1, 64))[:, 60].max(), float(NORM['clip_obs'])))
def arrival_arrays_W(Wd, s, beta, gamma):
    Ws, A7s, ARMs = replay(Wd, trD, eps_v, TMAX, s=s, beta=beta, gamma=gamma, w_floor=None)
    n = len(eps_v); karr = np.zeros(n); depth = np.zeros(n); clear = np.zeros(n); flips = []
    for i, e in enumerate(eps_v):
        trv = int(trev_v[i]); o = trD['obs'][e]; dtop = o[:, 51] - (o[:, 9] + 0.08)
        above = np.where(dtop[:trv] > 0.012)[0]; tc = int(above[-1]) + 1 if len(above) else 0
        clear[i] = Ws[i, tc] - gw_v[i]
        hit = np.where(Ws[i, tc:trv+25] <= gw_v[i] + 1.0)[0]; ta = tc + int(hit[0]) if len(hit) else trv + 25
        karr[i] = trv - ta; depth[i] = -dtop[min(ta, trv)]
        flips.append((np.sign(ARMs[i, trv-30:trv-3][:, [1, 3]]) != np.sign(trD['PRE'][e, trv-30:trv-3][:, [1, 3]])).mean())
    return (karr, depth, clear), np.mean(flips), np.median(Ws[np.arange(n), trev_v-15])
rows = []
for dl, lam_ in [(0.0, 1.0), (0.9, 1.0), (1.35, 1.5), (1.8, 2.0), (2.25, 2.5), (1.5, 2.0), (2.1, 2.0)]:
    Wd_ = build2(dl, 2.0, lam_) if dl > 0 else W0d
    for gnm, (s_, b_, g_) in [('slow', (S_TG, B_TG, G_TG)), ('slow-15%', (0.050, B_TG, G_TG)), ('FAST', (S_TR, B_TR, G_TR))]:
        arr, fl, w15m = arrival_arrays_W(Wd_, s_, b_, g_); karr, depth, clear = arr
        rows.append(dict(delta=dl, lam=lam_, gripper=gnm, good=good_share(arr, 4, 0.008, 4.0), good_len=good_share(arr, 6, 0.004, 2.0), blocked=(clear < 4).mean(), top_edge=((clear >= 4) & (depth < 0.008)).mean(),
                         late=((clear >= 4) & (karr < -4)).mean(), karr_med=np.median(karr), w15_med=w15m, arm_sign_flips=fl))
print(pd.DataFrame(rows).round(3).to_string())
```