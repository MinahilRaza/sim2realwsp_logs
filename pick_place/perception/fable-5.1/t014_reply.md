HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm white noise to the carton-position observation; the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so the hand descends ~2 cm off the true carton, knocks or pushes it, and the grasp fails or comes too late.

Noise alone flips the gripper command in only 0.3% of steps (2% during carry) and jitters arm actions by ~0.013, so the bias is the dominant, fixable cause and the residual noise should cost little. I now compare two variants of the input-side fix quantitatively — (A) exact milk_pos correction + quaternion-linear correction of milk_to_eef_pos, and (B) exact milk_pos correction + constant correction of milk_to_eef_pos — by how well each reproduces the original policy's actions on de-biased target observations, per phase (pre-grasp/grasp/carry/place), including gripper-sign agreement at the grasp onsets. I expect A to have clearly smaller residuals, especially in carry/place where the gripper orientation differs from the reach orientation; I then save A.

```python
q0, J, f0 = taylor(O[mask_task][:,52:56].mean(0))
def make_edit(use_quat=True, q0=q0, J=J, f0=f0):
    Wrel = W0o[:,0:3]/std_rel[None,:]; Wabs = W0o[:,7:10]/std[7:10][None,:]
    Wn = W0o.copy(); 
    if use_quat:
        c = f0 + J@(mean_q-q0); Wn[:,52:56] = W0o[:,52:56] - Wrel@(J*std_q[None,:])
    else:
        c = G_tr[mask_pre].mean(0)   # constant gripper-frame bias during reach
    bn = b0o - Wabs@b - Wrel@c
    We = dict(W); We['W0']=Wn; We['b0']=bn; return We
W_A = make_edit(True); W_B = make_edit(False)
A_A = fwdc(W_A, Otg); A_B = fwdc(W_B, Otg)
gfirst_tg = tg['phase_first_step'][:,1]
mask_pre_tg = (T < np.where(gfirst_tg<0,500,gfirst_tg)[:,None])
for nm,mk in [('pre-grasp',mask_pre_tg),('grasp',ph_tg[:,:,1]),('carry',ph_tg[:,:,3]),('place',ph_tg[:,:,4]),('all',np.ones_like(mask_pre_tg))]:
    for lbl,Ax in [('orig',A_orig),('A quat-lin',A_A),('B const',A_B)]:
        d = np.abs(Ax-A_ref)[mk]
        print(f'{nm:10s} {lbl:11s} mean|dA| arm {d[:,:7].mean():.4f} grip {d[:,7].mean():.4f} | grip sign disagree {(np.sign(Ax[...,7])!=np.sign(A_ref[...,7]))[mk].mean()*100:.2f}%  max arm {d[:,:7].max():.3f}')
# per-episode residual for A
print('per-episode mean|dA| (A):', np.round(np.abs(A_A-A_ref).mean((1,2)),4))
```