HYPOTHESIS: A 3-step action delay plus a 1.22 times stronger arm response destabilise the lateral/yaw feedback of the policy (joints 0, 2, 4, 6). The vertical-plane rows (1, 3, 5) are the same policy but joint 1 is saturated almost everywhere in the approach, so scaling those rows changes the approach path and not just its speed.

The check failed, and B, the edit saved in run 22, is wrong. In the band 10 to 15 cm above the cube the hand closes the x error at +2.64 with the original but -0.67 with B (it moves away) while z closes about twice as fast (1.73 to 3.61). The x/z ratio turns from +1.4 to about 0 at every height below 15 cm, which means the hand would come down next to the cube. The cause is joint 1: its raw output has a median of 2.33 and is above 1 in 99% of the far states, so scaling row 1 by 0.425 leaves it at about 1 while joints 3 and 5 fall to 0.425. My time estimate in run 21 counted only motion along the original direction and could not see this, so its "149 steps" is not valid for B, and it is not reliable for A or C either. Uniform scaling has the same problem, because any s between about 0.43 and 1 leaves joint 1 at 1.

The physics points to leaving the vertical rows nearly alone: their recorded oscillation power is 0.9, 1.8 and 4.4 times training against 27 to 35 for the lateral joints, and their critical gain is 1.0 (10th percentile 0.85). Restoring them by 1/1.22 = 0.82 gives the training loop gain, so joint 1 stays clipped as before and joints 3 and 5 move as in training. Candidate C did miss my 95% rule in four of six sets (0.86, 0.94, 0.96, 0.93), and I should not hide that behind the new criterion. The direction criterion is added after the fact, because B failed it, and I am reporting it as such. I now compute direction and path ratios for C and the intermediate (0.175, 0.6), the stability numbers on the same sets as before, and the failures split into those that also fail at delay 0 (a property of the linear model at that state) and those that only fail with the delay. The pass bar for direction, set before I look: x/z closing ratio at least 0.8 of the original in each band from 5 to 15 cm, and cosine at least 0.95 in far, near and held. If C passes direction and only misses stability on states that also fail at delay 0, C is the edit; otherwise I will look at a different structure and not at a fourth ratio.

```python
def vecscale(sv):
    W={k:v.copy() for k,v in P.items()}; W['W2']=(P['W2']*sv[:,None]).astype(P['W2'].dtype); W['b2']=(P['b2']*sv).astype(P['b2'].dtype); return W
def sv(sl,ss,r1=None):
    s=np.ones(8); s[LAT]=sl; s[SAG]=ss; 
    if r1 is not None: s[1]=r1
    return s
Cset={'orig (gain 1.22 plant)':None,'B':sv(0.175,0.425),'C (0.175,0.82)':sv(0.175,0.82),'D (0.175,0.6)':sv(0.175,0.6)}
XF=np.concatenate([tr['obs'][e][fa_(tr['obs'][e])] for e in range(100) if tr['success'][e]]); HF=-XF[:,9]
XN=np.concatenate([tr['obs'][e][fn_(tr['obs'][e])] for e in range(100) if tr['success'][e]]); XH=np.concatenate([tr['obs'][e][held(tr['obs'][e])] for e in range(100) if tr['success'][e]])
bands=[(0.1,0.15),(0.07,0.1),(0.05,0.07)]
def ratio(v,X):
    h_=-X[:,9]; gx=X[:,7]; rx=(v[:,0]*np.sign(gx)/(np.abs(gx)+5e-3)).mean(); rz=(-v[:,2]/h_).mean(); return rx/rz
G=1.22
for lab,svv in Cset.items():
    W=P if svv is None else vecscale(svv)
    if svv is None: v0=G*vel(P,XF); lab='orig'
    vF=G*vel(W,XF); vN=G*vel(W,XN); vH=G*vel(W,XH); o0=vel(P,XF); oN=vel(P,XN); oH=vel(P,XH)
    cosm=lambda a,b: np.round(np.median((a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-9)),3)
    rat=[]
    for lo,hi in bands:
        m=(HF>=lo)&(HF<hi); rat.append(round(float(ratio(vF[m],XF[m])/ratio(o0[m],XF[m])),2))
    print(lab,'| x/z closing ratio vs orig (bands 10-15,7-10,5-7cm)',rat,'| cos far/near/held',cosm(o0,vF),cosm(oN,vN),cosm(oH,vH),'| speed ratio far/near/held',np.round(np.median(np.linalg.norm(vF,axis=1)/np.linalg.norm(o0,axis=1)),2),np.round(np.median(np.linalg.norm(vN,axis=1)/np.linalg.norm(oN,axis=1)),2),np.round(np.median(np.linalg.norm(vH,axis=1)/np.linalg.norm(oH,axis=1)),2))
# stability with separation: fails only with delay vs also at delay 0
def stabf(sV,ob,C,AC,d,g=1.0):
    W=vecscale(sV); Kq,Kv,Ka=K_raw(W,ob); return np.array([np.abs(np.linalg.eigvals(closed3(g*Kq[i],g*Kv[i],g*Ka[i],C,AC,d))).max()<=1.001 for i in range(len(ob))])
for lab,svv in list(Cset.items())[1:]:
    print(lab)
    for nm,ob in SS.items():
        s3=stabf(svv,ob,ctg,acc_tg,3); s0=stabf(svv,ob,ctr,acc_tr,0); s4=stabf(svv,ob,ctg,acc_tg,4); sg=stabf(svv,ob,ctg,acc_tg,3,1.2)
        print('    ',nm,'stable d3',round(float(s3.mean()),2),'fails at d3 but OK at d0:',int((~s3&s0).sum()),'/',len(ob),' d4',round(float(s4.mean()),2),'gain1.2',round(float(sg.mean()),2))
```

Candidates other than C I will not add in this loop.