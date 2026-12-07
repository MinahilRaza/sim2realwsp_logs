HYPOTHESIS: The target delays every action (arm and gripper) by 3 steps (150 ms) and halves the joint controller stiffness (kp about 25 instead of 50, still critically damped). The loop gain of the lateral/wrist joints (j0, j2, j4, j6) is too high for that delay, so they enter a limit cycle (period 13–16 steps) that makes the gripper close prematurely above the cube and knock it.

Candidate A passes checks 1, 3 and 4. All signs and the gripper row are preserved, and ρ<1 in 100% of the 560 sampled states, against 1–8% originally. The lateral approach RMS drops from 0.42–0.59 to 0.13–0.19, the training level. In the original target rollouts about 32–37% of executed lateral commands had the opposite sign to what the policy wanted at that moment, which is direct evidence of phase error. Check 2 fails partly: the sagittal ×0.75 lowers the saturated j3 drive from 0.99 to 0.90, which would bend the descent path relative to training. I will therefore compare sagittal variants that keep j1 and j3 at full strength and only soften the wrist pitch j5, which has the highest sagittal gain. I will look at both the descent drive and ρ, including the k=5 and low-kp variations. I will also evaluate the commands on calm, chatter-averaged training approach states, because those are the states a stable loop would visit.

```python
def vec(l,j1,j3,j5):
    s=np.full(7,l); s[1]=j1;s[3]=j3;s[5]=j5; return s
C={'A lat.3 sag.75':vec(.3,.75,.75,.75),'B lat.3 j5 .5':vec(.3,1,1,.5),'C lat.3 only':vec(.3,1,1,1),'D lat.3 j1 1 j3 .85 j5 .6':vec(.3,1,.85,.6),'E lat.35 j5 .5':vec(.35,1,1,.5)}
Kall=[[k[:7] for k in gains(W_o,D['obs'][e,t].astype(float))] for D,E,ts in [(tr,range(0,100,4),[25,45,65,85,105,130,200,400]),(tg,range(0,20),[25,65,105,130,200,400])] for e in E for t in ts]
Aap=np.array([avg_obs(tr['obs'][e].astype(float),t) for e in range(100) for t in (30,40,50,60,70)]); Uap=out_raw(W_o,Aap)[:,:7]
for nm,s in C.items():
    txt=[]
    for lab,mod in [('k3',mod_tg),('k5',kpmod(5,.5)),('k4',kpmod(4,.5)),('k3 kp.35',kpmod(3,.35)),('k3 kp1',kpmod(3,1.0)),('train',mod_tr)]:
        r=np.array([rho_osc(Amat(*mk(K,s,0),mod,list(range(7)))) for K in Kall]); txt.append(f'{lab} {np.median(r):.3f}/{np.percentile(r,95):.3f}/{(r>1).mean():.2f}')
    print(nm,'| rho med/p95/frac>1:',' ; '.join(txt)); 
    print('     calm approach commands mean',np.clip(s*Uap,-1,1).mean(0),'(orig',np.clip(Uap,-1,1).mean(0),')')
```