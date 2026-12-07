HYPOTHESIS: The target environment has a weaker, delayed joint controller (kp ≈ 20 instead of 50, plus a 100 ms action delay), so joint velocities during the approach are ~0.72× the training values; the policy's gripper-close decision is driven mainly by joint_vel, reads the slow velocities as "nearly stopped", and closes early/high, toppling or missing the carton.

The last run confirmed the controller difference per joint (train kp ≈ 50, target kp ≈ 19–23; damping also about halved) and showed that the observation fields themselves (relative pos/quat, finger symmetry) are computed identically in both environments, so the change is purely in the dynamics. My saved edit rescales the joint_vel input columns of W0 by 1/0.72 so that the network sees training-range velocities in the target. Now I will (1) verify the saved edit is intact, (2) check on all 20 target episodes where the edited policy would first commit to closing (height above carton, lateral error) versus the training commit distribution, and (3) verify that the rescaled target velocities fall inside the training distribution per joint and phase. If the edit works as intended, edited-policy commit heights on target states should move into the training band (dz ≈ 0.04–0.07 m), and the velocity histograms should overlap; if ep10/15 still commit high, I will look for a second out-of-distribution cue there.

```python
import numpy as np, os
W = current_weights()
W0o = load_original('W0'); W0e = load('W0')
jv = OBS_FIELDS['joint_vel']
ratio = W0e[:, jv] / W0o[:, jv]
print('edited:', edited(), 'ratio joint_vel cols', np.unique(np.round(ratio,4)), 'other cols equal:',
      np.allclose(np.delete(W0e, range(jv.start, jv.stop), axis=1), np.delete(W0o, range(jv.start, jv.stop), axis=1)))

tr = np.load('/data/train_rollouts.npz'); tg = np.load('/data/target_rollouts.npz')
Wo = {k: load_original(k) for k in NAMES}
def acts(Wd, obs):
    return policy_forward(Wd, obs.reshape(-1,64))[-1].reshape(obs.shape[0], obs.shape[1], -1)
a_tr_o = acts(Wo, tr['obs']); a_tr_e = acts(W, tr['obs'])
a_tg_o = acts(Wo, tg['obs']); a_tg_e = acts(W, tg['obs'])

def commit_step(a7, k=5):
    # first step where a7>0 holds for k consecutive steps
    pos = a7 > 0
    for t in range(len(a7)-k):
        if pos[t:t+k].all(): return t
    return -1

def geom(obs, t):
    milk = obs[t, 7:10]; eef = obs[t, 49:52]
    return milk[2]-0.8, eef[2]-milk[2], np.linalg.norm(eef[:2]-milk[:2])

print('\nTARGET per-episode: success, orig commit (dz, dxy), edited commit (dz,dxy), recorded first grasp')
for e in range(20):
    co = commit_step(a_tg_o[e,:,7]); ce = commit_step(a_tg_e[e,:,7])
    g1 = geom(tg['obs'][e], co) if co>=0 else (np.nan,)*3
    g2 = geom(tg['obs'][e], ce) if ce>=0 else (np.nan,)*3
    print(f"ep{e:2d} succ={int(tg['success'][e])} orig t={co:3d} dz={g1[1]:.3f} dxy={g1[2]:.3f} | edit t={ce:3d} dz={g2[1]:.3f} dxy={g2[2]:.3f} | grasp_first={tg['phase_first_step'][e,1]}")

# training commit heights (original and edited)
dz_o=[];dz_e=[]
for e in range(100):
    co = commit_step(a_tr_o[e,:,7]); ce = commit_step(a_tr_e[e,:,7])
    if co>=0: dz_o.append(geom(tr['obs'][e],co)[1])
    if ce>=0: dz_e.append(geom(tr['obs'][e],ce)[1])
print('\nTRAIN commit dz orig: pct10/50/90', np.percentile(dz_o,[10,50,90]).round(3), ' edited:', np.percentile(dz_e,[10,50,90]).round(3))
```