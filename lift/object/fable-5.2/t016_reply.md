HYPOTHESIS: The target cube is larger and about 4.8 times heavier; the hover drops about 1 cm because (1) the heavier load pulls the policy's finite-gain height feedback down by about 6 mm and (2) the policy reads the wider finger opening on the larger cube and lowers its lift command by a further 3-4 mm, which leaves the cube at the edge of the 0.84 m success height; a finger collision with the larger cube during descent is a secondary failure.

The training drops are a different mechanism from the target problem: the cube is held by an edge or by its top (finger opening 1.2-1.6 cm, or the cube 2.4 cm below the grip site) and creeps out of the fingers over about 20 steps while the gripper command stays positive. The gripper command pattern during carrying is similar in both environments (18% against 23% of steps negative, never more than two in a row), so I see no gripper-command change to make. Now I need an offline model that predicts how an edit moves the hover, since I cannot run episodes. I will build a joint-space version of the equilibrium argument: measure by finite differences the policy's response matrix K (change in mean clipped arm action per radian of each joint, moving end effector and cube consistently through the estimated Jacobian), then predict the configuration shift caused by an extra load as K^-1 times the extra standstill action. The test is whether applying the measured load difference, plus the wider finger reading, to the training hold states reproduces the observed joint shift between training and target holds (joint 1 +0.043 rad, joint 3 +0.059 rad, height -8.7 mm). If it does, the model can be trusted to size the fix.

```python
# full Jacobian from joints to eef position and to eef quats (regression on hold steps of both envs)
def reg_map(o, mk, src, dst):
    d_s = (o[:, 1:, src] - o[:, :-1, src]); d_d = (o[:, 1:, dst] - o[:, :-1, dst])
    m = mk[:, :-1] & mk[:, 1:]
    M, *_ = lstsq(d_s[m], d_d[m], rcond=None)
    pred = d_s[m] @ M
    r2 = 1 - ((d_d[m] - pred) ** 2).sum(0) / ((d_d[m] - d_d[m].mean(0)) ** 2).sum(0)
    return M.T, r2
allo = np.concatenate([tr['obs'], tg['obs']], 0); allm = np.concatenate([hold_tr2, hold_tg2], 0)
Jp, r2p = reg_map(allo, allm, slice(10, 17), slice(45, 48))      # [3,7]
Jq, r2q = reg_map(allo, allm, slice(10, 17), slice(48, 52))      # eef_quat [4,7]
Jqs, r2qs = reg_map(allo, allm, slice(10, 17), slice(52, 56))    # eef_quat_site [4,7]
print('r2 pos', r2p.round(3), 'quat', r2q.round(3), 'quat_site', r2qs.round(3))
Jz = Jp[2]
print('Jz', Jz.round(3))

def shift_config(obs, dq):
    # consistent rigid shift of the arm+held cube by joint displacement dq (7,)
    o = obs.copy()
    o[:, 10:17] += dq; o[:, 17:24] = np.cos(o[:, 10:17]); o[:, 24:31] = np.sin(o[:, 10:17])
    dp = Jp @ dq
    o[:, 45:48] += dp; o[:, 0:3] += dp                      # cube moves with the hand; g2c unchanged
    o[:, 48:52] += Jq @ dq; o[:, 52:56] += Jqs @ dq
    return o

def mean_act(Wd, obs):
    return np.clip(policy_forward(Wd, obs)[-1], -1, 1).mean(0)

def response_matrix(Wd, obs, eps=0.01):
    K = np.zeros((7, 7))
    for j in range(7):
        dq = np.zeros(7); dq[j] = eps
        K[:, j] = -(mean_act(Wd, shift_config(obs, dq))[:7] - mean_act(Wd, shift_config(obs, -dq))[:7]) / (2 * eps)
    return K

K_tr = response_matrix(W, obs_h_tr); K_tg = response_matrix(W, obs_h_tg)
print('\nK (train hold) = -d mean action / d q  [rows actions, cols joints]:'); print(K_tr.round(2))
print('singular values K_tr:', np.linalg.svd(K_tr, compute_uv=False).round(2))
print('singular values K_tg:', np.linalg.svd(K_tg, compute_uv=False).round(2))
print('height stiffness along pure lift (u = Jz.a per m): train %.2f target %.2f' % (Jz @ K_tr @ np.linalg.pinv(Jp) @ np.array([0, 0, 1.0]), Jz @ K_tg @ np.linalg.pinv(Jp) @ np.array([0, 0, 1.0])))

# validation: predict train->target configuration shift from the extra load (+ finger reading effect)
a_eq_tr = res['hold_train'][:, 3]; a_eq_tg = res['hold_target'][:, 3]
d_load = a_eq_tg - a_eq_tr
print('\nextra standstill action (target - train):', d_load.round(4))
# equilibrium: mean_act(q0 + dq) = a_eq_tr + d_load  ->  -K dq = d_load  -> dq = -K^-1 d_load
dq_load = -np.linalg.solve(K_tr, d_load)
print('predicted dq from load only:', dq_load.round(4), ' -> d eef (x,y,z) mm', (Jp @ dq_load * 1000).round(1))
# finger reading effect: on train hold states widen fingers by the observed mean difference
dfin = obs_h_tg[:, 56:58].mean(0) - obs_h_tr[:, 56:58].mean(0)
o_w = obs_h_tr.copy(); o_w[:, 56:58] += dfin
d_fing = mean_act(W, o_w)[:7] - mean_act(W, obs_h_tr)[:7]
print('finger reading shift', dfin.round(4), '-> action change', d_fing.round(4))
dq_both = -np.linalg.solve(K_tr, d_load - d_fing)
print('predicted dq load + finger reading:', dq_both.round(4), ' -> d eef (x,y,z) mm', (Jp @ dq_both * 1000).round(1))
q_tr = obs_h_tr[:, 10:17].mean(0); q_tg = obs_h_tg[:, 10:17].mean(0)
print('OBSERVED dq (target hold - train hold):', (q_tg - q_tr).round(4), ' -> d eef mm', (Jp @ (q_tg - q_tr) * 1000).round(1), ' observed d eef mean mm', ((obs_h_tg[:, 45:48].mean(0) - obs_h_tr[:, 45:48].mean(0)) * 1000).round(1))
```