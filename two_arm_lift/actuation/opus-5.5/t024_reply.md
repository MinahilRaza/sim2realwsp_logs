HYPOTHESIS: robot0's joint damping is halved in the target environment. A correct fix must restore the physical closed loop (commands plus plant), and the linearised comparison has to take the saturation of commands into account.

The closed-loop comparison came out against A: its distance to the training closed loop under the target plant is 0.55, vs 0.33 for the uncorrected policy, while C (s = 0.87) and E change little. I suspect two artefacts. First, at saturated joints the reference loop has zero policy feedback, but A desaturates some of them and so brings back the policy's own feedback s·J there. Second, freezing 14 units may perturb the policy's Jacobians (its local gains) much more than its action values. To separate the two, I will add idealised linearised references to the same metric. V2 = clip(s·clip(pre) − K·v) is the exact emulation and should give a distance near 0 if the metric is consistent. V1 = clip(s·pre − K·v) is the best additive correction without unit costs. I will also measure A's freeze-only version (s = 1, K = 0) under the training plant, which isolates the Jacobian damage from freezing. A small V2 distance and a large freeze-only distance would mean the unit repurposing, not the damping idea, is what hurts A, and that I need a cheaper way to inject damping.

```python
def jac_virtual(OB, s=0.87, K=2.0, mode='V2'):
    Jq, Jv, Ja, pre = jac_robot0(W, OB)   # orig, saturated rows zeroed
    v = np.array(OB)[:, 40:47]
    if mode == 'V2':
        z = s*np.clip(pre,-1,1) - K*v
        Jq2, Jv2, Ja2 = s*Jq, s*Jv - K*np.eye(7)[None], s*Ja
    else:  # V1: clip(s*pre - Kv), needs unsaturated-at-edit derivative of pre
        Jq_u, Jv_u, Ja_u = jac_raw(W, OB)
        z = s*pre - K*v
        Jq2, Jv2, Ja2 = s*Jq_u, s*Jv_u - K*np.eye(7)[None], s*Ja_u
    out = np.abs(z) > 1
    for Jx in (Jq2, Jv2, Ja2): Jx[out] = 0.0
    return Jq2, Jv2, Ja2
def jac_raw(Wx, OB, eps=1e-4):
    base_pre = preclip(Wx, np.array(OB))[:, 0:7]; N=len(OB)
    Jq = np.zeros((N,7,7)); Jv = np.zeros((N,7,7)); Ja = np.zeros((N,7,7))
    for j in range(7):
        Oq = np.array([recompute_robot0(o_.astype(float), o_[19:26].astype(float)+eps*np.eye(7)[j], o_[40:47].astype(float), o_[47:54].astype(float)) for o_ in OB])
        Jq[:,:,j] = (preclip(Wx, Oq)[:,0:7]-base_pre)/eps
        Ov = np.array(OB, dtype=float); Ov[:,40+j] += eps; Jv[:,:,j] = (preclip(Wx, Ov)[:,0:7]-base_pre)/eps
        Oa = np.array(OB, dtype=float); Oa[:,47+j] += eps*10; Ja[:,:,j] = (preclip(Wx, Oa)[:,0:7]-base_pre)/(eps*10)
    return Jq, Jv, Ja
for lab_, OB in [('train states', OBS_free_tr), ('target states', OBS_free_tg)]:
    J0 = jac_robot0(W, OB); Mref = closed_loop_M(*J0[:3], kd=14.14)
    for name in ['V2', 'V1']:
        Jx = jac_virtual(OB, mode=name); Mt = closed_loop_M(*Jx, kd=7.07)
        print('%-14s %-4s target-plant dist k1 %.3f k4 %.3f' % (lab_, name, np.median(mdist(Mt,Mref,1)), np.median(mdist(Mt,Mref,4))))
    Jf = jac_robot0(A_freeze_only, OB); Mf = closed_loop_M(*Jf[:3], kd=14.14)
    print('%-14s freeze-only (train plant) dist k1 %.3f k4 %.3f' % (lab_, np.median(mdist(Mf,Mref,1)), np.median(mdist(Mf,Mref,4))))
    # Jacobian change from freezing
    print('   rel change of Jv by freezing: %.3f, of Jq: %.3f, of Ja: %.3f' % (np.linalg.norm(Jf[1]-J0[1])/np.linalg.norm(J0[1]), np.linalg.norm(Jf[0]-J0[0])/np.linalg.norm(J0[0]), np.linalg.norm(Jf[2]-J0[2])/np.linalg.norm(J0[2])))
```