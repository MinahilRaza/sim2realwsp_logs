HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation; the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so the hand descends ~2 cm off the true carton, knocks or pushes it, and the grasp fails or comes too late.

The first-layer bias-cancellation edit works as intended offline: on the raw target observations the edited policy reproduces the original policy's actions on exactly de-biased observations with mean |ΔA| = 0.005 (vs 0.070 for the unedited policy), i.e. it removes 93% of the action error, and the W0 changes are small (quaternion-column norms change by 0.08–0.8 out of ~2.1). Two refinements to settle before saving: (a) which expansion point q0 minimises the residual over the task-relevant phases (pre-grasp through place), and (b) how much damage the residual 3 mm noise does — I'll measure, on training observations, how often 3 mm noise flips the sign of the gripper command and how large the arm-action jitter is by phase, since a feed-forward policy cannot filter this and it bounds what the edit can achieve. If gripper sign flips under noise are rare during grasp/carry, I expect the edited policy's target success to approach the training rate.

```python
mask_task = mask_pre | mask_grasp | ph_tr[:,:,3] | ph_tr[:,:,4]
cands = {'pre+grasp mean': Qsel.mean(0), 'all-steps mean': Q.mean(0), 'task-steps mean': O[mask_task][:,52:56].mean(0), 'carry mean': O[ph_tr[:,:,3]][:,52:56].mean(0)}
def taylor(q0):
    q0=q0/np.linalg.norm(q0); Jm=np.zeros((3,4))
    for k in range(4):
        dq=np.zeros(4); dq[k]=h; Jm[:,k]=(f(q0+dq)-f(q0-dq))/(2*h)
    return q0, Jm, f(q0)
for nm,qc in cands.items():
    q0c,Jc,f0c = taylor(qc)
    ex = G_tr[mask_task]; ap = f0c + (O[mask_task][:,52:56]-q0c)@Jc.T
    exg = G_tg.reshape(-1,3); apg = f0c + (Otg[...,52:56].reshape(-1,4)-q0c)@Jc.T
    print(f'{nm:16s} train task-steps mean abs err {np.abs(ex-ap).mean(0)} rms {np.sqrt(((ex-ap)**2).mean()):.4f} | target all rms {np.sqrt(((exg-apg)**2).mean()):.4f}')
# noise sensitivity on training obs
rng = np.random.default_rng(1)
P = perturbed(O, False, False, 0.003, seed=1)
An = fwdc(W, P)
flip = (np.sign(An[...,7]) != np.sign(A0c[...,7]))
for nm,mk in [('pre-grasp',mask_pre),('grasp',mask_grasp),('carry',ph_tr[:,:,3]),('place',ph_tr[:,:,4]),('all',np.ones_like(mask_pre))]:
    print(f'{nm:10s} gripper sign flips under 3mm noise: {flip[mk].mean()*100:.2f}%  mean|a7| {np.abs(A0c[mk][:,7]).mean():.2f}  arm jitter {np.abs(An-A0c)[mk][:,:7].mean():.4f}')
# how saturated is the gripper command during grasp (held) in training?
print('grasp-phase a7 quantiles', np.quantile(A0c[mask_grasp][:,7],[0.01,0.05,0.1,0.5]))
```