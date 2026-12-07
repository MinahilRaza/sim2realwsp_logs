HYPOTHESIS: The target environment has a slower, softer arm (about 0.71x joint speed, fitted kp about 22 vs 48) plus a 2-step action dead time; the policy reads the lower joint velocities as "approach finished", so it commands the gripper closed mid-approach, the fingers flap, and the carton is knocked over or badly grasped.

Run 41 confirmed the saved edit is exactly the recomputed one: only W0 columns 35-41 and b0 differ, `/work/best_1` equals `/work/edited`, and the edited net on target observations equals the original net fed velocities divided by 0.71 (max difference 4e-7). The pre-grasp close share on target states fell from 0.380 to 0.271 and the median gripper command went from -0.29 to -0.79, while holding commands were preserved (0.874 to 0.919). That mask is coarse, though: it includes the legitimate closing just before contact and the long tails of episodes that never grasp, so the drop looks smaller than in my earlier matched-state analysis (0.305 to 0.129). I will now compute a cleaner version restricted to the first approach while the hand is still far from the carton, where any close command is premature, and also split it by whether the fingers are open. If the edit addresses the cause, premature close commands far from the carton on target states should drop to about the training level. If they stay high, the velocity misreading is not the main driver.

```python
import numpy as np
np.random.seed(0)
sl = slice(35, 42)
def act(W, obs):
    return np.asarray(policy_forward(W, obs)[-1])
def far_approach(d, dmin):
    # steps 5..first grasp (or first time the hand comes within dmin of the carton), hand farther than dmin from the carton
    E = d['obs'].shape[0]
    dist = np.linalg.norm(d['obs'][:, :, 7:10] - d['obs'][:, :, 49:52], axis=2)
    g = d['phase_first_step'][:, 1].astype(int)
    m = np.zeros((E, 500), bool)
    for e in range(E):
        near = np.where(dist[e, 5:] < dmin)[0]
        end = 5 + near[0] if len(near) else 500
        if g[e] >= 0: end = min(end, g[e])
        end = min(end, 200)          # first approach only (training grasp p90 = 107, target slower by 1/0.71)
        m[e, 5:end] = True
    return m, dist
rows = []
for dmin in [0.08, 0.12, 0.20]:
    for name, d in [('target', tg), ('training(all 100)', tr)]:
        m, dist = far_approach(d, dmin)
        obs = d['obs'].reshape(-1, 64)
        ao = act(Worig, obs).reshape(-1, 500, 8); ae = act(Wcur, obs).reshape(-1, 500, 8)
        fo = (d['obs'][:, :, 60] - d['obs'][:, :, 61])          # finger opening (m)
        eps_o = np.mean([(ao[e][m[e], 7] > 0).any() for e in range(d['obs'].shape[0]) if m[e].any()])
        eps_e = np.mean([(ae[e][m[e], 7] > 0).any() for e in range(d['obs'].shape[0]) if m[e].any()])
        print('d>%.2f %-18s n=%5d close share original %.3f edited %.3f | episodes with any close cmd original %.2f edited %.2f | recorded min finger opening (median over eps) %.4f m'
              % (dmin, name, m.sum(), (ao[m][:, 7] > 0).mean(), (ae[m][:, 7] > 0).mean(), eps_o, eps_e,
                 np.median([fo[e][m[e]].min() for e in range(d['obs'].shape[0]) if m[e].any()])))
# per target episode: recorded flapping and predicted command change on its far-approach states
m, dist = far_approach(tg, 0.12)
obs = tg['obs'].reshape(-1, 64)
ao = act(Worig, obs).reshape(-1, 500, 8); ae = act(Wcur, obs).reshape(-1, 500, 8)
fo_t = tg['obs'][:, :, 60] - tg['obs'][:, :, 61]; fo_r = tr['obs'][:20, :, 60] - tr['obs'][:20, :, 61]
print('ep | target ok | train ok | far-approach steps | close share orig -> edited | min finger opening target (train, same steps)')
for e in range(20):
    k = m[e]
    print('%2d | %d | %d | %3d | %.2f -> %.2f | %.4f (%.4f)' % (e, tg['success'][e], tr['success'][e], k.sum(), (ao[e][k, 7] > 0).mean(), (ae[e][k, 7] > 0).mean(), fo_t[e][k].min(), fo_r[e][:max(k.sum(), 6) + 5].min()))
with open('/work/notes.md', 'a') as f:
    f.write('\n## Run 41-42 (after restart): verification\n- /work/edited == recomputed edit == /work/best_1 (W0 cols 35-41, b0). edited(obs) == original(obs with vel/0.71) to 4e-7.\n- Coarse pre-grasp mask (all steps before first grasp): target close share 0.380 -> 0.271, median a7 -0.29 -> -0.79; holding 0.874 -> 0.919; training 0.321 -> 0.231.\n- Scale sensitivity (target pre-grasp close share): 0.60 0.256, 0.65 0.261, 0.71 0.271, 0.78 0.289, 0.85 0.314, 1.0 0.380 -> smooth, no tuning cliff.\n- Run 42: far-from-carton approach metric (see output). READY TO FINALISE.\n')
print('notes updated')
```