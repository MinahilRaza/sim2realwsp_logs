HYPOTHESIS: The 3-step action delay drives the lateral joints into a slow limit cycle that keeps rattling the arm during grasping and holding, so the gripper command flips and the cube is dropped or missed. The x lag in the approach is a common side effect of the delay, and it does not explain which episodes fail.

The x-lag idea does not survive this run: success and failure episodes have practically the same x lag at t=20 (2.30 vs 2.23 cm) and at t=90 (2.70 vs 2.90 cm), and the numbers of close attempts overlap (successes 5,4,3,3,4,7,4,7,2,5; failures 3,10,4,7,6,8,3,4,4,2). I drop it as the explanation of failure, while noting that the approach path itself is delayed by about 6 steps with an extra 0.9 cm deeper undershoot in x (−0.137 vs −0.128). With 500 steps per episode the policy gets several attempts, so success depends on whether a grasp is kept to the end. The next question is what happens between a successful grasp (cube z above 0.84) and its loss: how many lifts and drops each episode has, whether a7<0 runs of 5 or more steps precede each drop (the gripper integrator needs about 5 consecutive opens to reach zero command), and how large the lateral oscillation is at that time compared with train holds. I will also compute a7 on the wobble-removed observations during the hold to see whether removing lateral wobble removes these opening runs. If drops come from a7-runs that vanish without wobble, the lateral scale is a targeted cause-level fix; if drops happen with a7 closed and large velocities, the hold-phase dynamics are to blame instead.

```python
def runs(mask):
    r=[]; c=0
    for x in mask:
        if x: c+=1
        else:
            if c: r.append(c)
            c=0
    if c: r.append(c)
    return r
def lift_drop(O):
    """list of (start,end) lifted segments cz>0.84; end = first step after which cz<0.83"""
    segs=[]; on=False
    for t in range(len(O)):
        z=O[t,2]
        if not on and z>0.84: on=True; st=t
        elif on and z<0.83: segs.append((st,t)); on=False
    if on: segs.append((st,None))
    return segs
def analyse(O,A,nm):
    n=len(O); nl=nd=0; ok=0; open_runs=[]; info=[]
    for e in range(n):
        segs=lift_drop(O[e]); nl+=len(segs); ok+=int(O[e,-1,2]>0.84)
        for a,b in segs:
            if b is None: continue
            nd+=1
            w0=max(a,b-25); seg=A[e,w0:b,7]; rl=[r for r in runs(seg<0)]
            qv=O[e,w0:b,F['joint_vel']] if False else O[e][w0:b,31:38]
            info.append((e,a,b,max(rl) if rl else 0,float((A[e,w0:b,7]<0).mean()),float(np.sqrt((qv[:,LAT]**2).mean())),float(O[e,b-1,56]-O[e,b-1,57]),float(O[e,b,9])))
    print(nm,'lift segments',nl,'drops',nd,'final lifted',ok,'/',n)
    if info:
        I=pd.DataFrame(info,columns=['ep','lift','drop','max a7<0 run in last 25 steps','frac a7<0','lat v rms','fw at drop','dz at drop'])
        print(I.round(3).to_string(index=False)); print('   median max open run',I['max a7<0 run in last 25 steps'].median(),' frac drops with a run>=5:',(I['max a7<0 run in last 25 steps']>=5).mean())
analyse(OTa[:100],ATa[:100],'train (first 100)')
analyse(OGa,AGa,'target')
# hold phase comparison: lateral velocity rms and action rms while lifted (cz>0.84), train vs target
def holdstats(O,A):
    m=O[:,:,2]>0.84; m[:,:100]=False
    v=np.sqrt((O[:,:,31:38][m][:,LAT]**2).mean(0)); a=A[m][:,LAT]; return v.round(3), np.sqrt((a**2).mean(0)).round(2), (A[m][:,7]<0).mean().round(3), m.mean().round(3)
print('hold lateral v rms, action rms, frac a7<0, frac of steps lifted: train',holdstats(OTa[idx],ATa[idx]),' target',holdstats(OGa,AGa))
# a7 runs on lifted steps: raw vs wobble-free observations (target): longest opening run per lifted segment
Sfull=np.array([wobble_free(OGa[e]) for e in range(20)])
a_raw=np.asarray(policy_forward(W,OGa.reshape(-1,60))[-1],float).reshape(20,500,8)[:,:,7]; a_sm=np.asarray(policy_forward(W,Sfull.reshape(-1,60))[-1],float).reshape(20,500,8)[:,:,7]
ls=(OGa[:,:,2]>0.84)
def rr(a): 
    L=[]
    for e in range(20):
        for r in runs((a[e]<0)&ls[e]): L.append(r)
    return L
print('target lifted steps: frac a7<0 raw %.3f smoothed %.3f; runs>=5: raw %d smoothed %d (of %d lifted steps); mean |run| %.2f vs %.2f'%((a_raw[ls]<0).mean(),(a_sm[ls]<0).mean(),sum(x>=5 for x in rr(a_raw)),sum(x>=5 for x in rr(a_sm)),ls.sum(),np.mean(rr(a_raw)) if rr(a_raw) else 0,np.mean(rr(a_sm)) if rr(a_sm) else 0))
```