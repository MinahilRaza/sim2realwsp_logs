HYPOTHESIS: The target environment's handle_pos sensor reads +1.0 cm too far along world x (constant in every episode and at every step) and adds white Gaussian noise of 3 mm std per axis; both errors pass unchanged into handle_to_eef_pos, so the policy aims 1 cm away from the real handle, stalls about 5 cm short of it along the door normal, and never turns it in about a third of episodes.

Run 8 shows a clear failure signature. In the five target episodes that never turn the handle (5, 7, 9, 19, and 11), the gripper ends about 4.9 cm from the true handle along world y with the handle angle near zero, whereas successful episodes end at about 0.8 cm. Episode 12 turns the handle only to 0.51 rad and stalls, and three further successes (0, 8, 16) are slow, engaging the handle at steps 243 to 286 instead of about 90. So roughly 9 of 20 target episodes are disturbed, against 2 of 20 in matched training. The same stall appears in the two matched training failures, so the bias makes an existing rare failure mode common rather than creating a new one. Next I will examine how the policy reads these inputs: the normalisation scale and clip range for the handle fields (a bias correction in b0 is only exact if the inputs are not clipped), and how sensitive the actions are to the noise alone, including whether the noise shifts the mean action through the tanh units, which the arm would not filter out.

```python
print('clip_obs', NORM['clip_obs'], 'epsilon', NORM['epsilon'])
mu, var = NORM['obs_mean'], NORM['obs_var']; sd = np.sqrt(var + NORM['epsilon'])
for name in ('door_pos', 'handle_pos', 'door_to_eef_pos', 'handle_to_eef_pos', 'eef_pos', 'hinge_qpos', 'handle_qpos'):
    print(f'{name:18s} mean {mu[F[name]]}  std {sd[F[name]]}')
xn_tr = normalize(O_tr.reshape(-1, 64)); xn_tg = normalize(O_tg.reshape(-1, 64))
print('\nnormalised range of handle fields: train', xn_tr[:, [3, 4, 5, 10, 11, 12]].min(0), xn_tr[:, [3, 4, 5, 10, 11, 12]].max(0))
print('                                  target', xn_tg[:, [3, 4, 5, 10, 11, 12]].min(0), xn_tg[:, [3, 4, 5, 10, 11, 12]].max(0))
print('fraction of clipped entries overall: train', (np.abs(xn_tr) >= NORM['clip_obs'] - 1e-6).mean(0).round(4)[[3, 4, 5, 10, 11, 12]], ' any field train:', (np.abs(xn_tr) >= NORM['clip_obs'] - 1e-6).mean(), ' target:', (np.abs(xn_tg) >= NORM['clip_obs'] - 1e-6).mean())
print('bias 0.01 m in normalised units: handle_pos x', 0.01 / sd[3], ' handle_to_eef x', 0.01 / sd[10], ' ; noise 0.003 m ->', 0.003 / sd[3:6], 0.003 / sd[10:13])

# noise effect on TRAIN states (clean env): std and mean shift of the action under handle noise N(0, 3mm)
rng = np.random.default_rng(0)
Otr = O_tr.reshape(-1, 64); a0 = policy_act(W, Otr)
S = 16; acc = np.zeros_like(a0); acc2 = np.zeros_like(a0)
for s in range(S):
    e = rng.normal(0, 0.003, size=(Otr.shape[0], 3)).astype(np.float32)
    On = Otr.copy(); On[:, 3:6] += e; On[:, 10:13] += e
    a = policy_act(W, On); acc += a - a0; acc2 += (a - a0) ** 2
mshift = (acc / S).reshape(100, 500, 8); nstd = np.sqrt(acc2 / S).reshape(100, 500, 8)
print('\nnoise-induced action std (rms over all train steps), per action dim:', np.sqrt((nstd ** 2).mean((0, 1))))
print('noise-induced MEAN action shift, mean over all steps:', mshift.mean((0, 1)))
print('noise-induced MEAN action shift, rms over steps (includes MC error ~std/4):', np.sqrt((mshift ** 2).mean((0, 1))))
print('typical action magnitude rms:', np.sqrt((a0 ** 2).mean(0)))
for a, b in [(0, 30), (30, 60), (60, 90), (90, 130), (130, 200), (200, 500)]:
    print(f'steps {a:3d}-{b:3d}: noise std', np.sqrt((nstd[:, a:b] ** 2).mean((0, 1))).round(3), ' mean shift', mshift[:, a:b].mean((0, 1)).round(3))
```