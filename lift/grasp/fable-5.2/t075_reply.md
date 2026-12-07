HYPOTHESIS: the cube is about three times heavier in the target environment; it is clamped off-centre between asymmetric fingers (a configuration absent from training), and the policy's extrapolated responses to both the off-centre cube reading and the asymmetric finger readings press the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The new version is saved and verified, with a copy in /work/best_2. Across all 120 recorded episodes it changes nothing before contact (mean arm change 0.000 to 0.008 up to step 86, no gripper sign flips before step 78). The largest post-contact changes are again exactly the troubled episodes (target 15, 16, 6 and 18; the frozen or failed training episodes), while the median episode changes by 0.04 in training and 0.10 in the target. The two finger columns changed by about 95% of their norm even though the policy's output on symmetric fingers is identical. That confirms the midpoint direction was never constrained by training: the two finger readings were perfectly anti-correlated, so their individual weights were arbitrary.

That suggests a systematic check rather than finding such directions one at a time. I will take the normalised observations of closed-hand states in training, find the directions with very little training variance, and measure how far the target's closed-hand, stall, jam and frozen states move along them. Any direction where the target varies many times more than training is another reading the heavy cube pushes out of range. I expect tilt and finger midpoint at the top, and I want to know whether anything else is there (for example finger velocity asymmetry) that the policy also responds to.

```python
# closed-hand states: opening < 65 mm and cube within 3 cm of the grip height
def closed_hand(O): return (opening(O) < 65) & (opening(O) > 20) & (np.abs(O[:, 9]) < 0.03)
Xtr = normalize(allTr[closed_hand(allTr)]); allTg = Go.reshape(-1, 60); Xtg = normalize(allTg[closed_hand(allTg)])
print('closed-hand states: train', len(Xtr), 'target', len(Xtg))
mu_x = Xtr.mean(0); C_ = np.cov((Xtr - mu_x).T)
evals, evecs = np.linalg.eigh(C_)
proj_tr = (Xtr - mu_x) @ evecs; proj_tg = (Xtg - mu_x) @ evecs
names60 = [None] * 60
for k, sl in OBS_FIELDS.items():
    for j, idx in enumerate(range(sl.start, sl.stop)): names60[idx] = f'{k}[{j}]'
ratio = (proj_tg ** 2).mean(0) / np.maximum((proj_tr ** 2).mean(0), 1e-12)
order = np.argsort(-ratio)
print('directions (principal axes of training closed-hand states) with the largest target/train mean-square ratio:')
for j in order[:14]:
    load_ = evecs[:, j]; top = np.argsort(-np.abs(load_))[:5]
    # how strongly does the ORIGINAL and the SAVED policy respond to a move along this direction of the size seen in the target (rms)?
    step = np.sqrt((proj_tg[:, j] ** 2).mean())
    Xs = Xtr[::40]
    def act_from_x(Wx, X):
        h0 = np.tanh(X @ Wx['W0'].T + Wx['b0']); h1 = np.tanh(h0 @ Wx['W1'].T + Wx['b1']); return np.clip(h1 @ Wx['W2'].T + Wx['b2'], -1, 1)
    resp_o = np.abs(act_from_x(W, Xs + step * load_) - act_from_x(W, Xs)).mean(); resp_s = np.abs(act_from_x(Wsaved2, Xs + step * load_) - act_from_x(Wsaved2, Xs)).mean()
    print(f'  axis {j:2d}: train sd {np.sqrt(evals[j]):.4f}, target rms {step:.3f}, ratio {ratio[j]:9.1f} | response original {resp_o:.3f}, saved {resp_s:.3f} | ' + ', '.join(f'{names60[t]} {load_[t]:+.2f}' for t in top))

# per-dimension check as well: normalised obs dims whose target closed-hand spread exceeds training
sd_tr = Xtr.std(0); sd_tg = Xtg.std(0)
print('\nper-reading spread in closed-hand states (normalised units), largest target/train ratios:')
for j in np.argsort(-(sd_tg / np.maximum(sd_tr, 1e-9)))[:10]:
    print(f'  {names60[j]:22s}: train sd {sd_tr[j]:.3f}, target sd {sd_tg[j]:.3f}, train range [{Xtr[:, j].min():+.2f},{Xtr[:, j].max():+.2f}], target range [{Xtg[:, j].min():+.2f},{Xtg[:, j].max():+.2f}]')
```