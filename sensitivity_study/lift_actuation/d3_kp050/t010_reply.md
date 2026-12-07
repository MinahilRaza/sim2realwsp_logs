HYPOTHESIS: The target delays every action by 3 steps (150 ms) and halves the joint controller stiffness (kp about 25 instead of 50, still critically damped). The policy's lateral/wrist joint loop gain is too high for that delay, so it enters a limit cycle with a period of about 13–16 steps that ruins alignment and gripper timing.

The linear loop from recorded-state gains gives a target spectral radius of 1.06–1.11 with a period of 13–16 steps, matching the oscillation seen. In training the same loop only chatters at a period of about 2 steps, which is harmless. The gains are very uneven: j0/j2/j4/j6 (lateral, yaw) have |Kq| of about 35–130 per rad, while the sagittal joints j1/j3/j5 have 5–30. A rough phase argument for a 0.175 s effective delay plus 0.09 s lag gives a critical gain of about 60/rad without lead and about 80/rad with lead of about the lag time. Next I will look at the two subsystems separately, the lateral one {0,2,4,6} and the sagittal one {1,3,5}. I will report their eigen-gains and how ρ responds to a lead term (Kv += T·Kq, the state predictor) and a few row gains. If lateral is the culprit and sagittal is already stable, the edit should touch the lateral rows only.

```python
LAT=[0,2,4,6]; SAG=[1,3,5]
print('max quat step', np.abs(np.diff(tr['obs'][:,:,48:56],axis=1)).max((0,1)), np.abs(np.diff(tg['obs'][:,:,48:56],axis=1)).max((0,1)))
print('quat means', tr['obs'][:,20:80,48:56].mean((0,1)))
def eigK(W,D,E,ts,block):
    g=[]
    for e in E:
        for t in ts:
            K=gains(W,D['obs'][e,t].astype(float)); g.append(np.sort(np.linalg.eigvals(K[0][np.ix_(block,block)]).real)[0])
    return np.median(g)
sets=[('tr 30,60',tr,range(0,100,5),[30,60]),('tr held 110,200',tr,range(0,100,5),[110,200]),('tg 30,60',tg,range(20),[30,60])]
for n,D,E,ts in sets: print(n,'most negative eig Kq lateral',eigK(W,D,E,ts,LAT),'sagittal',eigK(W,D,E,ts,SAG))
def rho_table(W,D,E,ts,label):
    Ks=[gains(W,D['obs'][e,t].astype(float)) for e in E for t in ts]
    for T in [0,0.09,0.15]:
        for s in [1.0,0.5,0.3]:
            rL=[];rS=[];rLt=[]
            for Kq,Kv,Ka in Ks:
                Kq,Kv,Ka=Kq[:7],Kv[:7],Ka[:7]
                # lateral only: rows LAT active, sag rows frozen, and vice versa
                aL=np.isin(range(7),LAT); aS=np.isin(range(7),SAG)
                rL.append(loop(s*Kq,s*(Kv+T*Kq),s*Ka,mod_tg,aL)); rS.append(loop(s*Kq,s*(Kv+T*Kq),s*Ka,mod_tg,aS)); rLt.append(loop(s*Kq,s*(Kv+T*Kq),s*Ka,mod_tr,aL))
            rL=np.array(rL);rS=np.array(rS);rLt=np.array(rLt)
            print(f'{label} T={T:.2f} s={s:.1f} target lateral rho med {np.median(rL[:,0]):.3f} p90 {np.percentile(rL[:,0],90):.3f} per {np.median(rL[:,1]):.1f} | target sagittal med {np.median(rS[:,0]):.3f} p90 {np.percentile(rS[:,0],90):.3f} | train lateral med {np.median(rLt[:,0]):.3f}')
for n,D,E,ts in sets: rho_table(W,D,E,ts,n)
```