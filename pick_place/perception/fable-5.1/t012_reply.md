HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation; the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so the hand descends ~2 cm off the true carton, knocks it over or pushes it (in 8 of 10 target failures the carton is displaced 6–22 cm and tilts before any grasp, vs <2 cm in training), and the grasp fails or comes too late.

The mechanism is confirmed: in training the carton barely moves before grasp, while in the target the biased approach collides with it. The fix I will build makes the first layer subtract the bias from both carton-position inputs: exactly for milk_pos (a b0 shift), and for milk_to_eef_pos by subtracting the gripper-frame bias R(q)^T b, approximated to first order in the eef_quat inputs (a change to W0's four eef_quat columns plus b0). Before saving, the offline check is: on the recorded target observations (which carry the bias), the edited policy must reproduce the original policy's actions on exactly de-biased observations (residual only from the first-order approximation), and I report the residual action differences by phase; I also quantify how actions change on training observations (expected to shift, since the correction is then "wrong" by design).

```python
W0o, b0o = load_original('W0'), load_original('b0')
std_rel = std[0:3]; std_q = std[52:56]; mean_q = mean[52:56]
# expansion point: mean quaternion over pre-grasp and grasp steps in training
Qsel = np.concatenate([O[mask_pre][:,52:56], O[mask_grasp][:,52:56]])
q0 = Qsel.mean(0); q0 /= np.linalg.norm(q0)
J = np.zeros((3,4)); h=1e-5
for k in range(4):
    dq=np.zeros(4); dq[k]=h; J[:,k]=(f(q0+dq)-f(q0-dq))/(2*h)
f0 = f(q0)
exact = G_tr.reshape(-1,3); approx = f0 + (Q-q0)@J.T
print('Taylor approx err over all train steps: mean abs', np.abs(exact-approx).mean(0), 'rms', np.sqrt(((exact-approx)**2).mean(0)))
for nm,mk in [('pre',mask_pre),('grasp',mask_grasp),('carry',ph_tr[:,:,3]),('place',ph_tr[:,:,4])]:
    ex = G_tr[mk]; ap = f0 + (O[mk][:,52:56]-q0)@J.T
    print(f'  {nm}: mean abs err', np.abs(ex-ap).mean(0), 'max', np.abs(ex-ap).max(0))
# Build edit
Wrel = W0o[:,0:3] / std_rel[None,:]              # effect of a metre of rel-bias on pre-activations
Wabs = W0o[:,7:10] / std[7:10][None,:]
c_rel_const = f0 + J@(mean_q - q0)                # ĝ at x_q = 0
b0_new = b0o - Wabs@b - Wrel@c_rel_const
W0_new = W0o.copy()
W0_new[:,52:56] = W0o[:,52:56] - Wrel@(J*std_q[None,:])
W_edit = dict(W); W_edit['W0']=W0_new; W_edit['b0']=b0_new
print('|dW0 quat cols| norms', np.linalg.norm(W0_new[:,52:56]-W0o[:,52:56],axis=0), ' orig', np.linalg.norm(W0o[:,52:56],axis=0))
print('|db0| mean', np.abs(b0_new-b0o).mean(), 'max', np.abs(b0_new-b0o).max(), ' |b0| mean', np.abs(b0o).mean())
# Offline check 1: exact de-bias of target obs vs edited policy on raw target obs
def debias(Ob):
    P = Ob.copy(); P[...,7:10] -= b
    P[...,0:3] -= gframe_bias(Ob)
    return P
Otg_db = debias(Otg)
A_ref = fwdc(W, Otg_db)          # what original policy would do with true carton readings
A_edit = fwdc(W_edit, Otg)       # edited policy on actual target obs
A_orig = fwdc(W, Otg)
print('target: mean|A_edit - A_ref| arm', np.abs(A_edit-A_ref)[...,:7].mean(), 'grip', np.abs(A_edit-A_ref)[...,7].mean())
print('target: mean|A_orig - A_ref| arm', np.abs(A_orig-A_ref)[...,:7].mean(), 'grip', np.abs(A_orig-A_ref)[...,7].mean())
# Offline check 2: training obs — edited policy vs original (expect shift, like original under -bias)
A_tr_edit = fwdc(W_edit, O)
print('train: mean|A_edit - A0| arm', np.abs(A_tr_edit-A0c)[...,:7].mean(), 'grip', np.abs(A_tr_edit-A0c)[...,7].mean())
```