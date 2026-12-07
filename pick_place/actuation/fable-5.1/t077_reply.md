HYPOTHESIS: the policy reads the task phase/gripper timing from the joint-velocity pattern; the target arm (kp≈20 vs 50, 2-step delay) produces 0.72× velocities, out of the training range, so the policy closes too high and off-centre; the velocity rescale fixes the timing, and a closed-loop replay model will be used to judge lateral precision and compare alternatives.

The first replay deviates from the recorded trajectories by 1–3 cm and shifts commit times, and a likely culprit is the quaternion sign: the recorded eef_quat has w as low as −0.17, so it is MuJoCo's chain-composed body quaternion (sign not normalised), whereas I normalised w≥0; a sign flip negates four policy inputs. I will reproduce MuJoCo's composition — the product of the per-link rotation quaternions (RotX(α_i)⊗RotZ(θ_i) from the DH chain, flange, hand yaw offset), each factor with w≥0 — and compare it with the recorded eef_quat including sign; I will also check the sign convention of eef_quat_site and of milk_to_eef_quat against the data. If the chain product matches the recorded sign in all samples, I rebuild the replay with it and re-validate; residual mismatches would point to other observation-generation details.

```python
def qx(th): return np.array([np.sin(th/2),0,0,np.cos(th/2)])
def qz(th): return np.array([0,0,np.sin(th/2),np.cos(th/2)])
def chain_quat(q):
    Q=np.array([0,0,0,1.0])
    for (a,d,al),th in zip(DH,q): Q=qmul(Q,qmul(qx(al),qz(th)))
    Q=qmul(Q,qz(-np.pi/4))   # hand yaw offset
    return Q
samp=[(e,t) for e in range(0,100,9) for t in range(0,500,11)]
match=[];match_site=[];match_rel=[]
for e,t in samp:
    q=tr['obs'][e,t,jp]; Qc=chain_quat(q); Qd=tr['obs'][e,t,OBS_FIELDS['eef_quat']]
    match.append(np.sign(Qc@Qd)*np.abs(Qc@Qd))
    Qs=R_to_quat(quat_to_R(Qd)@R_SITE); Qsd=tr['obs'][e,t,OBS_FIELDS['eef_quat_site']]; match_site.append(Qs@Qsd)
    if t>0:
        Qp=tr['obs'][e,t-1,OBS_FIELDS['eef_quat']]; rq=qmul(qinv(Qp),tr['obs'][e,t-1,mq]); match_rel.append(rq@tr['obs'][e,t,OBS_FIELDS['milk_to_eef_quat']])
match=np.array(match); print('chain quaternion vs recorded eef_quat: dot products min/max', match.min().round(4), match.max().round(4), ' frac sign-flipped', np.mean(match<0).round(3))
print('eef_quat_site = w>=0 quat of R_eef*Rz(-90): dot min', np.min(match_site).round(4))
mr=np.array(match_rel); print('milk_to_eef_quat = inv(eef_{t-1})*milk_{t-1} (raw sign): dot min/max', mr.min().round(4), mr.max().round(4), ' frac negative', np.mean(mr<0).round(3))
# alternative: hand yaw offset sign +45 or different order
match2=[]
for e,t in samp[:200]:
    q=tr['obs'][e,t,jp]; Q=np.array([0,0,0,1.0])
    for (a,d,al),th in zip(DH,q): Q=qmul(Q,qmul(qx(al),qz(th)))
    Q=qmul(Q,qz(+np.pi/4)); match2.append(Q@tr['obs'][e,t,OBS_FIELDS['eef_quat']])
print('with +45deg offset: dot min/max', np.min(match2).round(3), np.max(match2).round(3))
```