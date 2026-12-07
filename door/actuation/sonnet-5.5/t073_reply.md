The gated alternative restores j1 to 1.0 at the stall and in the critical frames, but the linear handle-angle gate is not selective. It changes approach-phase actions by about 0.28–0.30 mean |Δa| on both train and the successful target episodes, against about 0.12 for the gain edit, with changes of up to 0.5 in a single frame. The units it gates are not silent at h ≈ 0, and a layer-0 linear input cannot make a one-sided gate. It would perturb the behaviour that already works, so I'm rejecting it as a submission candidate. The gain edit stays.

Next I'll check the gain edit for robustness across initial states, since the test episodes will have other yaws and placements. The metric is response matching: how closely the edited policy's torque command in the target dynamics reproduces the response the original policy produced in the training dynamics, by phase and by yaw bin. For the original policy in the target, the response ratio is simply ρ ≈ 0.61. For the edited policy it is ρ times the effect of the gain after clipping. I'll also report the per-frame direction fidelity (cosine similarity) and the predicted handle speed per failing episode against its yaw.

```python
rho = 0.61      # target/train one-step action response (c4'/c4, mean over identified joints j0,j1,j4,j5,j6)
O_tr_all = tr['obs'].reshape(-1,64); yaw_frame = np.repeat(yaw_tr, 500)
a_o = actW(Wo, O_tr_all)[:,:7]; a_e = actW(We, O_tr_all)[:,:7]
ph_tr = phase_of(O_tr_all)
def match(mask):
    num = (rho*a_e*a_o)[mask].sum(); den = (a_o*a_o)[mask].sum()
    return num/den
def cos_sim(mask):
    A = rho*a_e[mask]; B = a_o[mask]
    return ((A*B).sum(1)/(np.linalg.norm(A,axis=1)*np.linalg.norm(B,axis=1)+1e-9)).mean()
print('Response ratio (target dynamics + edited policy) / (train dynamics + original policy); orig-policy-in-target = %.2f' % rho)
print('phase                         all-yaw   yaw<0.90  0.90-0.97  >0.97   | cos-sim(all)')
for k in range(4):
    row = [match((ph_tr==k)&m) for m in [np.ones(len(ph_tr),bool), yaw_frame<0.90, (yaw_frame>=0.90)&(yaw_frame<0.97), yaw_frame>=0.97]]
    print(f'{names_ph[k]:28s}  ' + '   '.join(f'{r:.2f}' for r in row) + f'    | {cos_sim(ph_tr==k):.3f}')
# critical window on train frames: h in [0.95,1.15], at handle
mk = (O_tr_all[:,13]>0.95)&(O_tr_all[:,13]<1.15)&(np.linalg.norm(O_tr_all[:,10:13],axis=1)<0.05)&(O_tr_all[:,6]<0.1)
print('train critical window (h .95-1.15):  match %.2f  cos %.3f  n=%d' % (match(mk), cos_sim(mk), mk.sum()))
# frames where the original output is unsaturated (|pre|<0.55): edit should give match ~ rho*1.75/1.75..
pre_o = np.asarray(policy_forward(Wo, O_tr_all)[5])[:,:7]
uns = np.abs(pre_o).max(1) < 0.55
print('fully unsaturated train frames: match %.2f (n=%d)  [ideal = rho*g = %.2f]' % (match(uns), uns.sum(), rho*1.75))

# per failing target ep: predicted dh/step in its critical frames, orig vs edited, vs yaw
print('\nper-episode predicted handle speed in critical frames (beta_target), orig -> edit ; yaw')
for e in fail_t:
    o = tg['obs'][e]; h = o[:,13]; t_stop = np.argmax(h > h[-1]-0.02)
    idx = [t for t in range(t_stop+10) if 0.95 <= h[t] <= 1.15 and np.linalg.norm(o[t,10:13])<0.05]
    fr = o[idx]; d0 = (actW(Wo, fr)[:,:7]@b_tg[:7]).mean(); d1 = (actW(We, fr)[:,:7]@b_tg[:7]).mean()
    print(f' ep {e:2d} yaw {yaw_of(o[0]):.3f}: {d0:.4f} -> {d1:.4f}  (+{100*(d1/d0-1):.0f}%)   j1 sat frac {np.mean(actW(Wo,fr)[:,1]>0.999):.2f} -> {np.mean(actW(We,fr)[:,1]>0.999):.2f}')
```