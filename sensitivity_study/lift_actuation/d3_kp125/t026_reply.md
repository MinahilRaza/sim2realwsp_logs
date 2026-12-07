HYPOTHESIS: A 3-step action delay plus a 1.22 times stronger arm response destabilise the lateral/yaw feedback of the policy (joints 0, 2, 4, 6). Vertical-plane rows are near their stability limit, and since joint 1 is clipped on the approach, scaling them changes the path of the hand.

C does not pass the bar I set. Its x/z closing ratio is 0.64 to 0.76 (bar 0.8), and 12 of 480 states are unstable only because of the delay, so the rule says stop and look at a different structure. D is worse (0.18 to 0.33), and B is as bad as the last run showed. Part of my bar was also badly made. The 3-D cosine on near and held states (bar 0.95) is bound to fall when the lateral rows are cut to 0.175, which is the intended effect, so it cannot judge a lateral edit. I keep the vertical-plane x/z closing ratio and the far cosine, and replace the near/held cosine by the cosine of the (x, z) components only. I am changing that measure after seeing the numbers, and I say so.

The structural point is that joint 1 is clipped in the original (|raw1| median 2.33, above 1 in 99% of far states). Multiplying row 1 by any s between 0.43 and 1 leaves its executed command at 1 while rows 3 and 5 shrink, and the 1.22 plant gain makes that worse. Two structures do not have this problem. F leaves rows 1, 3, 5 unscaled, so the vertical plane keeps its direction exactly and just moves 1.22 times faster, and only the lateral rows are cut. G scales row 1 by the clip-equivalent factor: the median executed |clip(raw1)| over the median |raw1| on far states, times 0.82, so the clipped command and the 1.22 gain are both matched. Rows 3 and 5 get 0.82. Both are single choices derived from the data and not a scan. Before deciding, I need to look at raw1 in near and held states, because G only works if row 1 is clipped the same way there.

I run F and G next to C on the x/z ratio, the (x, z) cosine and the stability split, with one new test that the hold height must stand. The static equilibrium, recomputed with the edited gains, must stay above z = 0.845 for the lowest 10% of training held states. Pass bars, set now: x/z ratio at least 0.8 in all bands, (x, z) cosine at least 0.95 far, near and held, at most 5% of states failing only under delay, and the height condition. If both pass I take the one with fewer delay-only failures. If neither passes I will report it and look at a hidden-unit change.

```python
r1=raw(P,XF)[:,1]; rN=raw(P,XN)[:,1]; rH=raw(P,XH)[:,1]
for nm,r in (('far',r1),('near',rN),('held',rH)): print('row-1 raw |out|',nm,'10/50/90 pct',np.round(np.percentile(np.abs(r),[10,50,90]),2),'frac>1',round(float((np.abs(r)>1).mean()),2))
for j,nm in ((3,'row 3'),(5,'row 5')): print(nm,'far |raw| 50/90',np.round(np.percentile(np.abs(raw(P,XF)[:,j]),[50,90]),2),'frac>1',round(float((np.abs(raw(P,XF)[:,j])>1).mean()),2))
r1G=0.82*np.median(np.abs(np.clip(r1,-1,1)))/np.median(np.abs(r1)); print('G row-1 scale',round(float(r1G),3))
Cset2={'C':sv(0.175,0.82),'F (lat only)':sv(0.175,1.0),'G (row1 clip-eq)':sv(0.175,0.82,r1=r1G)}
def xz(a,b): 
    a,b=a[:,[0,2]],b[:,[0,2]]; return (a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-9)
def hold_height(svv):
    W=vecscale(svv); ob=SS['train held']; ob=ob[ob[:,2]>0.84]; z=static(P,ob); a_s=raw(W,z); K_=K_raw(W,z)[0]
    dz=np.array([J[2]@(-np.linalg.lstsq(K_[i],a_s[i,:7],rcond=1e-2)[0]) for i in range(len(z))]); return ob[:,2]+dz
print('train held static equilibrium cube z original',np.round(np.percentile(hold_height(sv(1,1)),[10,50]),4))
for lab,svv in Cset2.items():
    W=vecscale(svv); vF=G*vel(W,XF); o0=vel(P,XF); rat=[round(float(ratio(vF[(HF>=lo)&(HF<hi)],XF[(HF>=lo)&(HF<hi)])/ratio(o0[(HF>=lo)&(HF<hi)],XF[(HF>=lo)&(HF<hi)])),2) for lo,hi in bands]
    cx=[round(float(np.median(xz(vel(P,X_),vel(W,X_)))),3) for X_ in (XF,XN,XH)]
    only=0;tot=0;worst=1.0; f3=[]
    for nm,ob in SS.items():
        s3=stabf(svv,ob,ctg,acc_tg,3); s0=stabf(svv,ob,ctr,acc_tr,0); s4=stabf(svv,ob,ctg,acc_tg,4); sg=stabf(svv,ob,ctg,acc_tg,3,1.2)
        only+=int((~s3&s0).sum()); tot+=len(ob); f3.append(round(float(s3.mean()),2)); worst=min(worst,float(s4.mean()),float(sg.mean()))
    hz=hold_height(svv)
    print(lab,'| x/z ratio bands',rat,'| (x,z) cos far/near/held',cx,'| stable d3 per set',f3,'| delay-only fails',only,'/',tot,'| worst d4/gain1.2 stable',round(worst,2),'| hold z eq 10th pct, median',np.round(np.percentile(hz,10),4),np.round(np.median(hz),4),'frac>0.845',round(float((hz>0.845).mean()),2))
```

Afterwards I will write down which passes.