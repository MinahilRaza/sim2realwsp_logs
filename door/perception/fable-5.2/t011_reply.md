HYPOTHESIS: The target environment's handle_pos sensor reads +1.0 cm too far along world x (constant in every episode and at every step) and adds white Gaussian noise of 3 mm std per axis; both errors pass unchanged into handle_to_eef_pos, so the policy positions the gripper about 1 cm off along x, and in about a third of episodes the gripper is then blocked roughly 4 cm short of the handle and never turns it.

Run 10 gives the closed-loop evidence, and it splits into two groups. In the target episodes that engage the handle on time (1, 2, 4, 6, 10, 13, 14, 15, 17, 18), the gripper sits on average 0.8 cm further along +x relative to the true handle than in the matched training episode, with y and z unchanged, which is what regulating a +1 cm biased reading predicts. In the episodes that fail or are slow (0, 3, 5, 7, 8, 12, 16, 19), the gripper is instead held back by about 4 cm along y at steps 70 to 80, so it is blocked on the approach. The noise does not show up in the motion at all: high-frequency gripper jitter is 0.170 mm in the target against 0.166 mm in training. I therefore treat the bias as the cause and the noise as a minor factor. Now I will localise the bias inside the network: compute the shift it causes in each first-layer pre-activation, then test with counterfactual forward passes on the recorded target observations whether subtracting that shift from b0 restores the intended actions, across several correction strengths, for each input column separately, and for only the most affected units.

```python
W0, b0 = W['W0'].astype(np.float64), W['b0'].astype(np.float64)
BIAS_M = 0.01
dpre = W0[:, 3] * (BIAS_M / sd[3]) + W0[:, 10] * (BIAS_M / sd[10])     # shift of first-layer pre-activations caused by +1 cm on handle x
d3, d10 = W0[:, 3] * (BIAS_M / sd[3]), W0[:, 10] * (BIAS_M / sd[10])
print('pre-activation shift from bias: |dpre| mean %.4f  max %.4f ; from handle_pos-x column: mean %.4f ; from handle_to_eef-x column: mean %.4f' % (np.abs(dpre).mean(), np.abs(dpre).max(), np.abs(d3).mean(), np.abs(d10).mean()))
print('share of sum |dpre| in top 10/20/50/100 units:', [round(float(np.sort(np.abs(dpre))[::-1][:k].sum() / np.abs(dpre).sum()), 3) for k in (10, 20, 50, 100)])
order = np.argsort(-np.abs(dpre)); print('top 12 units', order[:12], dpre[order[:12]].round(3))

Otg = O_tg.reshape(-1, 64)
a_int = acts['clean'].reshape(-1, 8)          # intended action: original policy on the true handle position
a_nb = acts['nobias'].reshape(-1, 8)          # original policy on bias-removed (still noisy) observation
def act_with(b0_new=None, W0_new=None):
    Wn = dict(W)
    if b0_new is not None: Wn['b0'] = b0_new.astype(np.float32)
    if W0_new is not None: Wn['W0'] = W0_new.astype(np.float32)
    return Wn
def rms(a, b): return np.sqrt(((a - b) ** 2).mean(0))
print('\ncorrection strength sweep  b0 <- b0 - s*dpre : rms error vs intended action (joints 1-7, gripper) | max abs diff vs original-on-bias-removed-obs')
for s in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
    a = policy_act(act_with(b0 - s * dpre), Otg)
    print(f'  s={s:4.2f}  {rms(a, a_int).round(4)}  total {np.sqrt(((a - a_int) ** 2).mean()):.4f} | {np.abs(a - a_nb).max():.2e}')
print('\nsingle-column corrections (s=1):')
for nm, dd_ in (('handle_pos x only (obs 3)', d3), ('handle_to_eef x only (obs 10)', d10)):
    a = policy_act(act_with(b0 - dd_), Otg); print(f'  {nm:30s} total rms vs intended {np.sqrt(((a - a_int) ** 2).mean()):.4f}')
print('\ncorrect only the k most-shifted first-layer units:')
for k in (5, 10, 20, 50, 100, 150, 256):
    m = np.zeros(256); m[order[:k]] = 1
    a = policy_act(act_with(b0 - m * dpre), Otg); print(f'  k={k:3d} total rms vs intended {np.sqrt(((a - a_int) ** 2).mean()):.4f}')
```