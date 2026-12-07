HYPOTHESIS: The carton is about 3.7 cm shorter. The policy's approach is tuned to the training carton's top: its descent follows proprioception and its close onset follows arm-deceleration and finger-feedback cues, so in about half of target initial states the fingers first close above the shorter carton's top.

The grasp-state gate (the mean of the 7 sign-aligned layer-1 units) stays at −0.9 to −1.0 from close onset through finger closing until contact, and turns positive only once the carton is grasped (training: grasped share rises with the gate). In the target, where first closes miss, it stays at −1. So a gripper reluctance routed through these units, −δ·(1−gate)/2, acts like the uniform shift during the approach but vanishes while holding. Now I will prepare the actual weight edits:
- F2 as an exact input remap in W0/b0: joint_pos bias shift, cos/sin column mixing, eef z and milk z bias shifts, and the milk_to_eef shift.
- F1g as W2/b2 changes on the gate units.
First I need two checks: (a) whether the gripper-frame direction of world z, R^T·e_z, is nearly constant, so the milk_to_eef shift can be a constant bias; (b) whether any affected normalised input comes near clip_obs, which would break exact equivalence. Then I will run the release analysis with the gated version. Release statistics close to F2-alone (median −1 step, releases over the compartment about 90%) would confirm the gate removes the early-release risk.

```python
mu=NORM['obs_mean']; sd=np.sqrt(NORM['obs_var']+NORM['epsilon']); CLIP=NORM['clip_obs']; print('clip_obs',CLIP,'eps',NORM['epsilon'])
Rall=Rr.from_quat(np.r_[Oo.reshape(-1,64),To.reshape(-1,64)][:,52:56]).as_matrix()
ez_g=Rall[:,2,:]  # R^T e_z = third row of R
print('R^T e_z mean',ez_g.mean(0).round(4),'std',ez_g.std(0).round(4))
X_all=normalize(np.r_[Oo.reshape(-1,64),To.reshape(-1,64)])
idx_aff=list(range(0,3))+[9]+list(range(14,35))+[51]
print('max |x| of affected inputs (pre-clip, raw normalised):',np.abs(((np.r_[Oo.reshape(-1,64),To.reshape(-1,64)]-mu)/sd)[:,idx_aff]).max(0).round(2))
def make_F1g(W, delta, units=GATE_U, signs=GATE_S):
    Wn={k:v.copy() for k,v in W.items()}
    Wn['W2'][7,units]+=delta/2*signs/len(units); Wn['b2'][7]-=delta/2
    return Wn
for name,D in [('TRAIN',tr),('TARGET',tg)]:
    print(name)
    for dl in [0.3,0.5,0.8]:
        Wg=make_F1g(Worig,dl)
        O=D['obs']; out=[]
        for i in range(O.shape[0]):
            lift=D['phase_first_step'][i,2]
            if lift<0: continue
            o=O[i,lift:]
            pre=policy_forward(Wg,remap_h(o,DZH,dzm=DZM))[5][:,7]; pre0=policy_forward(Worig,o)[5][:,7]
            def rel(sg):
                y=0.0
                for k,v in enumerate(np.sign(sg)):
                    y=np.clip(y-FK_K*v,0,0.04)
                    if y>0.0245: return k
                return len(sg)-1
            r0=rel(pre0); r1=rel(pre); m0=o[r0,7:10]; m1=o[r1,7:10]
            ov=lambda m:(m[0]>-0.095)&(m[0]<0.10)&(m[1]>0.035)&(m[1]<0.28)
            out.append([r1-r0,ov(m0),ov(m1)])
        out=np.array(out,float)
        print(f'   F2 .037 + F1g delta {dl}: release shift median {np.median(out[:,0]):+.0f} p10 {np.percentile(out[:,0],10):+.0f} | >5 early {(out[:,0]<-5).mean():.2f} | over compartment orig {out[:,1].mean():.2f} new {out[:,2].mean():.2f}')
```