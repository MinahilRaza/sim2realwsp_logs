HYPOTHESIS: The target delays every action (arm and gripper) by 3 steps (150 ms) and halves the joint controller stiffness (kp about 25 instead of 50, still critically damped). The loop gain of the lateral/wrist joints (j0, j2, j4, j6) is too high for that delay, so they enter a limit cycle (period 13–16 steps) that makes the gripper close prematurely above the cube and knock it.

In training the close command is given at cz = −14±10 mm with the fingers fully open. In the target it fires at −25 to −50 mm, when the lateral sway drives a7 positive, so the fingers close on top of the cube. The three target episodes that closed at cz ≈ 0 (seeds 0, 13, 17) lifted at the first attempt. The sagittal overshoot needs little correction: the delay adds about 3.5 steps of motion, but the arm is also 0.72× slower while the fingers close at unchanged speed. I will now compare fundamentally different fixes on the linear model with delay and stiffness variations: lateral row gain, predictor only, all arm rows, and predictor plus gain. I will read off both the oscillatory ρ and the slow real modes (alignment speed), since a robust fix must be damped but still align within the 80–110 step approach.

```python
def mk(Kg,s,T,T_only_lat=True):
    Kq,Kv,Ka=Kg; S=s[:,None]; return S*Kq,S*(Kv+T*Kq),S*Ka
def slow_modes(A):
    ev=np.linalg.eigvals(A); r=np.sort(np.abs(ev[np.abs(np.angle(ev))<=0.1]))[::-1]; return r
def kpmod(k,ratio):
    # stiffness ratio r relative to training kp: rate ~ kd + extra
    kp=50*ratio; kd=2*np.sqrt(kp)+1.7; a=np.exp(-kd*dt); vss=kp*dt/kd*0.97; return dict(a=a,b=vss*(1-a),k=k,c=(0.0218,0.0285))
print('kpmod(3,.5)',kpmod(3,.5),'mod_tg',mod_tg)
pool=[(tr,range(0,100,8),[25,50,70,85]),(tr,range(0,100,8),[110,200]),(tg,range(0,20,2),[40,80,200])]
Kp=[[ [k[:7] for k in gains(W,D['obs'][e,t].astype(float))] for e in E for t in ts] for D,E,ts in pool]
vl=lambda x: np.where(np.isin(range(7),LAT),x,1.0)
cands={'orig':(vl(1.),0),'lat .5':(vl(.5),0),'lat .35':(vl(.35),0),'lat .3':(vl(.3),0),'lat .2':(vl(.2),0),'pred only T=.15':(np.ones(7),.15),'all arm .3':(np.full(7,.3),0),'lat .3 + T=.1':(vl(.3),.1),'lat .25 + T=.05':(vl(.25),.05),'lat .3 sag .75':(np.where(np.isin(range(7),LAT),.3,.75),0)}
for nm,(s,T) in cands.items():
    out=[]
    for k,r in [(3,.5),(5,.5),(2,.5),(3,.35),(0,1.0)]:
        mod=mod_tg if (k,r)==(3,.5) else (mod_tr if k==0 else kpmod(k,r))
        rr=[[rho_osc(Amat(*mk(K,s,T),mod,list(range(7)))) for K in Ks] for Ks in Kp]
        out.append(f'k{k} kp{r}: '+' '.join(f'{np.median(x):.2f}/{np.percentile(x,90):.2f}' for x in rr))
    sm=[slow_modes(Amat(*mk(K,s,T),mod_tg,LAT))[:3] for K in Kp[0] if len(slow_modes(Amat(*mk(K,s,T),mod_tg,LAT)))>=3]
    print(f'{nm:16s}','; '.join(out),'| slow lat modes',np.round(np.median(sm,0),3) if len(sm) else None)
```