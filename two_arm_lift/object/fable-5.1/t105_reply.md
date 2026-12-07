HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

Candidate 3 is saved and reproduces the checked forward passes. One refinement for robustness: the gripper-open unit currently reads only finger 1 (col 65/115), but the recorded finger positions are not always symmetric (e.g. 35.4 vs −38.4 mm when one finger rests on a loop member), so I will make the unit read the mean opening of both fingers, (q_f1 − q_f2)/2, which is insensitive to one finger being pushed. I will verify the second finger's sign convention from the data, rebuild, confirm the gate activations are essentially unchanged (same stall onsets covered, no t=0 bursts), save, and update the notes.

```python
print('finger sign check train: corr(col65,col66)=', np.round(np.corrcoef(O_tr[:,:,65].ravel(), O_tr[:,:,66].ravel())[0,1],3), ' means', np.round([mu[65],mu[66],mu[115],mu[116]],4), ' sds', np.round([sd[65],sd[66],sd[115],sd[116]],4))
def build_float3(d0,d1, band=(-0.038,-0.010), vthr=0.012, K=400.0, Kv=200.0, Kp=300.0, Kq=1000.0, gq_thr=0.025, G=4.0, lift_thr=0.92):
    Wn = build_float2(d0,d1,band=band,vthr=vthr,K=K,Kv=Kv,Kp=Kp,Kq=Kq,gq_thr=gq_thr,G=G,lift_thr=lift_thr)
    for u,(c1,c2) in [(Q0u,(65,66)),(Q1u,(115,116))]:   # opening = (q_f1 - q_f2)/2 ; +1 when opening > gq_thr
        Wn['W0'][u,:]=0.0
        Wn['W0'][u,c1]= Kq*sd[c1]/2; Wn['W0'][u,c2]= -Kq*sd[c2]/2
        Wn['b0'][u] = Kq*((mu[c1]-mu[c2])/2 - gq_thr)
    return Wn
W4 = build_float3(d0_saved, d1_saved)
g0_tg4, g1_tg4 = gate_act(O_tg, W4); g0_tr4, g1_tr4 = gate_act(O_tr, W4)
print('target gate-on steps c3 vs c4:', int((g0_tg3>0).sum()), int((g0_tg4>0).sum()), '|', int((g1_tg3>0).sum()), int((g1_tg4>0).sum()))
print('train  gate-on steps c3 vs c4:', int((g0_tr3>0).sum()), int((g0_tr4>0).sum()), '|', int((g1_tr3>0).sum()), int((g1_tr4>0).sum()))
print('early t<10 target:', int((g0_tg4[:,:10]>0).sum()), int((g1_tg4[:,:10]>0).sum()), ' (should equal 5,5 genuine onsets)')
ons=[]
for _,rw in dtg.iterrows():
    if rw.t0==0: continue
    e=int(np.where(tg['seed']==rw.seed)[0][0]); r=int(rw.arm); ons.append(float((g0_tg4 if r==0 else g1_tg4)[e,int(rw.t0)]))
print('gate at stall onsets (c4):', np.round(ons,2))
# unit value at t=0 states
print('Q unit at t=0 (target, arm0):', np.round(policy_forward(W4, O_tg[:,0])[2][:,Q0u],3))
```