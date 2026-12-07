HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's approach is an absolute-height descent whose gripper close is triggered by arm-deceleration and finger-feedback cues, so the fingers reach carton width about 3.6 cm too high and miss or grip the top edge.

The arm's free-space dynamics are almost perfectly linear and decoupled per joint: next-step joint change ≈ 0.035·q̇ + 1.0·(0.05·a), R² 0.995–0.9997. Next-step velocity has R² 0.92–0.999, and the same model holds in target data (R² 0.98–0.998). So a closed-loop surrogate of the approach phase, before any contact, is feasible from data. The missing piece is the finger model: I need to know whether the fingers follow an integrated target (robosuite's sign-integrating gripper, as I recall) and with what speed and lag. I will print finger position, finger velocity and gripper command for a few free-space closing and dithering sequences. Then I will fit and compare two data models, a direct sign-rate model and an integrated-target-plus-follower model, by next-step prediction error. The model with clearly smaller error will be used in the surrogate.

```python
for (D,O,Aa,i,t0,t1,lab) in [(tr,Oo,Oa,1,90,112,'TR s1'),(tg,To,Ta,0,70,95,'TG s0'),(tg,To,Ta,list(seeds_tg).index(8),44,74,'TG s8')]:
    print(lab, 'step: cmd fq fqv')
    print('  ', ' '.join(f"{t}:{Aa[i,t,7]:+.1f}/{O[i,t,60]*1000:.1f}/{O[i,t,62]*1000:.0f}" for t in range(t0,t1)))
# model 1: fq1 = fq + c1*fqv + c2*sign(a)
S=[];F=[];FV=[];F1=[];FV1=[];AH=[]
for i in range(100):
    g=tr['phase_first_step'][i,1]; g=g if g>0 else 150
    for t in range(5,min(g-1,150)):
        S.append(np.sign(Oa[i,t,7])); F.append(Oo[i,t,60]); FV.append(Oo[i,t,62]); F1.append(Oo[i,t+1,60]); FV1.append(Oo[i,t+1,62])
        AH.append([np.sign(Oa[i,t-k,7]) for k in range(1,5)])
S,F,FV,F1,FV1,AH=map(np.array,(S,F,FV,F1,FV1,AH))
m=(F>0.003)&(F<0.0395)
X1=np.c_[FV,S]; c1,_,_,_=np.linalg.lstsq(X1[m],F1[m]-F[m],rcond=None); e1=F1[m]-F[m]-X1[m]@c1
X2=np.c_[FV,S,AH]; c2,_,_,_=np.linalg.lstsq(X2[m],F1[m]-F[m],rcond=None); e2=F1[m]-F[m]-X2[m]@c2
cv,_,_,_=np.linalg.lstsq(np.c_[FV,S,AH][m],FV1[m],rcond=None); ev=FV1[m]-np.c_[FV,S,AH][m]@cv
print('model1 coef',c1.round(5),'rmse mm',np.sqrt((e1**2).mean())*1000,' | model2 (with 4 past signs) coef',c2.round(5),'rmse mm',np.sqrt((e2**2).mean())*1000)
print('fqv model coef',cv.round(4),'R2',1-(ev**2).sum()/((FV1[m]-FV1[m].mean())**2).sum(), ' std of fq step mm',(F1[m]-F[m]).std()*1000)
```