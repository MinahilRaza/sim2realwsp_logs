HYPOTHESIS: The target environment's handle_pos sensor reads +1.0 cm too far along world x (constant in every episode and at every step) and adds white Gaussian noise of 3 mm std per axis; both errors pass unchanged into handle_to_eef_pos, shifting the first-layer pre-activations by a fixed vector, so the policy positions the gripper about 1 cm off and is blocked short of the handle in about a third of episodes.

The drift numbers in run 15 are invalid and I discard them: the joint-velocity model I reused from run 7 was fitted on only the first 15 steps, where the actions barely vary, and it is unstable (spectral radius 3.8), so propagating anything through it explodes. The other results in that run stand. Noise on the handle x reading accounts for most of the action jitter (0.022 rms, against 0.007 for y and 0.010 for z), and x is the direction that carries the door-rotation information, so there is little that a denoising edit could safely remove. The per-step jitter is small even in the tail (99th percentile 0.11), and noise never flips the gripper command where the clean command exceeds 0.2 in magnitude. I will redo the drift bound with a physically motivated per-joint model, in which each joint's velocity depends only on its own previous velocity and its own action, fitted on all training steps, and I will check its stability and fit quality before using it.

```python
# per-joint (decoupled) velocity model fitted on ALL training steps: v_j[t+1] = al_j v_j[t] + g_j a_j[t] + c_j   (model of the data)
jv_all = fld(O_tr, 'joint_vel').astype(np.float64); A_all = tr['actions'].astype(np.float64)
al = np.zeros(7); g = np.zeros(7); r2 = np.zeros(7); r2_tg = np.zeros(7)
for j in range(7):
    X = np.stack([jv_all[:, :-1, j].ravel(), A_all[:, :-1, j].ravel(), np.ones(jv_all[:, :-1, j].size)], 1); y = jv_all[:, 1:, j].ravel()
    c, *_ = np.linalg.lstsq(X, y, rcond=None); al[j], g[j] = c[0], c[1]; r2[j] = 1 - ((X @ c - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    Xt = np.stack([jvT[:, :-1, j].ravel(), tg['actions'][:, :-1, j].astype(np.float64).ravel(), np.ones(jvT[:, :-1, j].size)], 1); yt = jvT[:, 1:, j].ravel()
    r2_tg[j] = 1 - ((Xt @ c - yt) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
print('per-joint model: alpha', al.round(3), '\n                 gain ', g.round(4), '\n                 R2 train', r2.round(3), ' R2 on target', r2_tg.round(3))
disp = 0.05 * g / (1 - al)
print('total displacement per unit one-step action (rad):', disp.round(4), ' (analytic guess for kp=50, critical damping: 0.05*50*0.05/(2*sqrt(50)) = %.4f)' % (0.05 * 50 * 0.05 / (2 * np.sqrt(50))))

da = (a_nb - a_int).reshape(20, 500, 8)[:, :, :7]      # noise-only action perturbation in the recorded target episodes
print('noise-only action perturbation rms per joint:', np.sqrt((da ** 2).mean((0, 1))).round(4))
def drift_over(T0, T1):
    v = np.zeros((20, 7)); q = np.zeros((20, 7))
    for t in range(T0, T1):
        vn = al * v + g * da[:, t]; q += 0.05 * 0.5 * (v + vn); v = vn
    return q
for T0, T1 in ((0, 10), (0, 20), (0, 40), (0, 60), (40, 60), (40, 80), (0, 80)):
    q = drift_over(T0, T1); dr = q @ Jm
    print(f'open-loop drift, steps {T0:2d}-{T1:2d}: joint rms (mrad) {(1000 * np.sqrt((q ** 2).mean(0))).round(2)} ; gripper rms (mm) xyz {(1000 * np.sqrt((dr ** 2).mean(0))).round(2)}  norm rms {1000 * np.sqrt((dr ** 2).sum(1).mean()):.2f}  max {1000 * np.sqrt((dr ** 2).sum(1)).max():.2f}')
# same calculation for the bias-induced perturbation the UNEDITED policy experiences (for scale): mean drift over the same windows
db = (acts['nonoise'] - acts['clean'])[:, :, :7]
v = np.zeros((20, 7)); q = np.zeros((20, 7))
for t in range(0, 20):
    vn = al * v + g * db[:, t]; q += 0.05 * 0.5 * (v + vn); v = vn
print('for scale, open-loop drift from the BIAS-induced action error over steps 0-20: gripper mean (mm) xyz', (1000 * (q @ Jm).mean(0)).round(2), ' norm of mean %.2f' % (1000 * np.linalg.norm((q @ Jm).mean(0))))
```