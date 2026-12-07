HYPOTHESIS: The target delays every action by 3 steps (150 ms) and halves the joint controller stiffness (kp about 25 instead of 50, still critically damped). The loop gain of the lateral/wrist joints (j0, j2, j4, j6) is too high for that delay, so they enter a limit cycle (period 13–16 steps) that ruins alignment and gripper timing, while the sagittal joints stay stable.

The table localises the problem. The lateral block is unstable in the target (ρ 1.06–1.12, period 12.5) at all three kinds of states. The sagittal block is stable (1.000) and needs no gain change. My first idea, a state predictor alone (extra lead T·v), makes things worse at full gain (ρ 1.14–1.27), because the existing Kv already supplies about 0.1 s of lead. Reducing the lateral gain stabilises the loop. I will now compute the critical gain scale per recorded state (where the oscillatory pair reaches |λ|=1) and the decay of the full 7-joint loop, so the scale follows from a gain-margin rule. I will also check how the gripper command depends on lateral error, finger width and finger velocity.

```python
def Amat(Kq,Kv,Ka,mod,rows):
    k=mod['k']; a,b=mod['a'],mod['b']; c0,c1=mod['c']; ca,cu=(-18.5,2.75) if k==0 else (-12.4,1.32)
    r=len(rows); Kq=Kq[np.ix_(rows,rows)];Kv=Kv[np.ix_(rows,rows)];Ka=Ka[np.ix_(rows,rows)]; I=np.eye(r)
    n=2*r+r*(k+1); A=np.zeros((n,n)); U=np.zeros((r,n)); U[:,:r]=Kq; U[:,r:2*r]=Kv+ca*Ka; U[:,2*r+r*k:2*r+r*(k+1)]+=cu*Ka
    Ud=U if k==0 else np.eye(n)[2*r+r*(k-1):2*r+r*k]
    Vn=np.zeros((r,n)); Vn[:,r:2*r]=a*I; Vn=Vn+b*Ud
    A[r:2*r]=Vn; A[:r,:r]=I; A[:r,r:2*r]+=c0*I; A[:r]+=c1*Vn; A[2*r:3*r]=U
    for i in range(1,k+1): A[2*r+r*i:2*r+r*(i+1),2*r+r*(i-1):2*r+r*i]=I
    return A
def rho_osc(A):
    ev=np.linalg.eigvals(A); c=ev[np.abs(np.angle(ev))>0.1]; return np.abs(c).max() if len(c) else 0.0
def crit(Kq,Kv,Ka,mod,rows):
    ss=np.concatenate([np.arange(0.05,2.0,0.05),np.arange(2,6,0.25)])
    for s in ss:
        if rho_osc(Amat(s*Kq,s*Kv,s*Ka,mod,rows))>1: return s
    return 6.0
for n,D,E,ts in [('tr 20-40',tr,range(0,100,5),[20,30,40]),('tr 50-85',tr,range(0,100,5),[50,65,85]),('tr held',tr,range(0,100,5),[110,160,250]),('tg 30-90',tg,range(20),[30,60,90]),('tg 120-400',tg,range(20),[130,200,300,400])]:
    Ks=[[k[:7] for k in gains(W,D['obs'][e,t].astype(float))] for e in E for t in ts]
    for nm,rows in [('lat',LAT),('sag',SAG)]:
        for mn,mod in [('target',mod_tg),('train',mod_tr)]:
            c=np.array([crit(*k,mod,rows) for k in Ks]); print(n,nm,mn,'critical scale p10/50/90',np.percentile(c,[10,50,90]))
    S=np.ones(7);S[LAT]=.4
    f=lambda S,T=0: np.array([rho_osc(Amat(S[:,None]*k[0],S[:,None]*(k[1]+T*k[0]),S[:,None]*k[2],mod_tg,list(range(7)))) for k in Ks])
    for lab,S2 in [('orig',np.ones(7)),('lat .5',np.where(np.isin(range(7),LAT),.5,1)),('lat .35',np.where(np.isin(range(7),LAT),.35,1)),('lat .25',np.where(np.isin(range(7),LAT),.25,1))]:
        r=f(S2); print('   full 7-joint osc rho target',lab,'med/p90',np.percentile(r,[50,90]))
# gripper row dependence
def grip_gain(D,e,t):
    o=D['obs'][e,t].astype(float); g={}
    M=obs_dq(o)
    Kq=gains(W,o)[0][7]
    f=1e-3; dw=np.zeros(60); dw[56]=1;dw[57]=-1; dg=np.zeros(60); dg[58]=1;dg[59]=-1
    gw=(out_raw(W,(o+f*dw)[None])[0,7]-out_raw(W,(o-f*dw)[None])[0,7])/(2*f); gg=(out_raw(W,(o+f*dg)[None])[0,7]-out_raw(W,(o-f*dg)[None])[0,7])/(2*f)
    return np.r_[Kq,gw,gg]
for n,D,E,ts in [('tr 40-70',tr,range(0,100,5),[40,60,70]),('tr 80-90',tr,range(0,100,5),[80,85,90]),('tr held',tr,range(0,100,5),[110,200])]:
    print(n,'a7 gains wrt q(7), finger pos, finger vel',np.median([grip_gain(D,e,t) for e in E for t in ts],0))
```