HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation; the policy reads the carton mainly through milk_to_eef_pos (gripper-frame, W0 column norms 5.3/4.9/3.3 vs 2.9/2.6/3.2 for milk_pos), so it steers the hand 2.1 cm off the true carton and grasps late or misses.

The counterfactual passes show the bias on the relative field accounts for most of the action change (mean |ΔA| 0.087 on arm vs 0.0125 for the absolute field), while the 3 mm noise alone changes actions by only ~0.017, so the bias is the main cause. The principled fix is to make the first layer subtract the bias from both carton-position inputs: exactly for milk_pos (constant b0 shift), and for milk_to_eef_pos via the gripper-frame bias R(q)^T b, which I can implement linearly in the eef_quat inputs by a first-order expansion around the typical gripper orientation (an edit to W0's quaternion columns plus b0). Before that I check how much the gripper-frame bias varies across phases and episodes, and how accurate a constant versus a quaternion-linear approximation is on all recorded gripper orientations.

```python
def gframe_bias(O):
    Rm = R.from_quat(O[...,52:56].reshape(-1,4)).as_matrix()
    return (Rm.transpose(0,2,1)@b).reshape(O.shape[:-1]+(3,))
G_tr = gframe_bias(O); G_tg = gframe_bias(tg['obs'])
pn = ['reach','grasp','lift','carry','place','back_off']
print('train: gripper-frame bias by phase (mean, std)')
print(' pre-grasp', G_tr[mask_pre].mean(0), G_tr[mask_pre].std(0))
for j in [1,3,4,5]:
    mk = ph_tr[:,:,j]; print(' ',pn[j], G_tr[mk].mean(0), G_tr[mk].std(0))
print(' all', G_tr.mean((0,1)), G_tr.std((0,1)))
print('target all', G_tg.mean((0,1)), G_tg.std((0,1)))
# quaternion stats
Q = O[...,52:56].reshape(-1,4); print('eef_quat mean', Q.mean(0), 'std', Q.std(0))
# sign consistency of quats (q and -q)
print('frac w<0', (Q[:,3]<0).mean(), 'frac x<0', (Q[:,0]<0).mean())
# linear approximation of R(q)^T b in q around q0 = mean quat (normalised): finite-difference Jacobian
q0 = Q.mean(0); q0/=np.linalg.norm(q0)
def f(q): 
    q=q/np.linalg.norm(q); return R.from_quat(q).as_matrix().T@b
J = np.zeros((3,4)); h=1e-5
for k in range(4):
    dq=np.zeros(4); dq[k]=h; J[:,k]=(f(q0+dq)-f(q0-dq))/(2*h)
f0=f(q0)
approx = f0 + (Q-q0)@J.T
exact = G_tr.reshape(-1,3)
print('const approx err (m): mean abs', np.abs(exact-f0).mean(0), 'max', np.abs(exact-f0).max(0))
print('linear approx err (m): mean abs', np.abs(exact-approx).mean(0), 'max', np.abs(exact-approx).max(0))
Qg = tg['obs'][...,52:56].reshape(-1,4); exg=G_tg.reshape(-1,3); apg = f0+(Qg-q0)@J.T
print('target: const err', np.abs(exg-f0).mean(0), np.abs(exg-f0).max(0), ' linear err', np.abs(exg-apg).mean(0), np.abs(exg-apg).max(0))
print('q0', q0, 'f0', f0); print('J\n', J)
```