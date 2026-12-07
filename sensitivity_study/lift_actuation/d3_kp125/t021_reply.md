HYPOTHESIS: A 3-step action delay plus a 1.22 times stronger arm response turn the policy's high-gain feedback into a limit cycle that also lengthens the negative runs of the sign-integrating gripper command. The oscillation appears to sit in the lateral/yaw joints (0, 2, 4, 6) and much less in the vertical-plane joints (1, 3, 5).

Attenuating vel/acc is out, by the rule I set before the run: its 10th percentile critical gain is 0.20 (0.25 for vel alone) against 0.35 for the original columns, so the velocity path is damping. It also changes the held-state arm action badly (cosine 0.37, mean vertical command from +0.019 to -0.122).

That last number also exposes two of my own errors. First, the hold-shift estimate of run 16 (-0.8 to -2.2 mm) used the mean chattering action of about 0. At reduced gain the chatter goes away and what matters is the static action at zero velocity, which run 19 shows is clearly downward, so that estimate and the "side effects look small" reading do not stand. Second, perturb() moves the gripper with a fixed cube. While grasped the cube moves with the hand and gtc does not change, so every "hold"/"held" gain and radius in runs 9 to 16 and 19 was computed on an inconsistent observation. The approach/far/near rows are unaffected, and they alone carry the claim that the delayed loop is unstable.

The 6 dB rule gives s = 0.175 for the original columns. That is the number the rule produced, and it probably makes the approach too slow for 500 steps. I am not going to quietly pick a larger s; I will test whether a structural reason exists to treat rows differently. Saturation fractions (run 6) jump in joints 0, 2, 4, 6 (0.01 to 0.21, 0.21 to 0.43, 0.02 to 0.38, 0.03 to 0.31) and hardly in 1, 3, 5. This run redoes the held gains with a cube that moves with the hand, splits the critical gain by the two joint groups, measures the target's velocity power by joint against training, finds the static hold equilibrium, and estimates time to lift for a few s. If the lateral group has a much lower critical gain, then scaling only those rows is the causal edit.

```python
from scipy.spatial.transform import Rotation as Ro
# angular-velocity Jacobian from eef_quat_site (xyzw assumed; check fit quality) and check that the held cube rotates with the hand
def rotvec_fit(d,eps,f,fld='eef_quat_site'):
    A=[];B=[];CQ=[]
    for e in eps:
        o=d['obs'][e]; m=f(o); m=m[:-1]&m[1:]
        r=(Ro.from_quat(o[1:,F[fld]])*Ro.from_quat(o[:-1,F[fld]]).inv()).as_rotvec()[m]
        c=(Ro.from_quat(o[1:,3:7])*Ro.from_quat(o[:-1,3:7]).inv()).as_rotvec()[m]
        A.append((o[1:,10:17]-o[:-1,10:17])[m]);B.append(r);CQ.append(c)
    A=np.concatenate(A);B=np.concatenate(B);CQ=np.concatenate(CQ);c_=np.linalg.lstsq(A,B,rcond=None)[0]
    return c_.T,1-((A@c_-B)**2).sum(0)/((B-B.mean(0))**2).sum(0),1-((A@c_-CQ)**2).sum(0)/((CQ-CQ.mean(0))**2).sum(0)
Jw,r2e,_=rotvec_fit(tr,range(100),lambda o:np.ones(len(o),bool)); _,_,r2c=rotvec_fit(tr,range(100),held)
print('angular Jacobian R2 eef',np.round(r2e,3),'| held cube rotation explained by eef rotation',np.round(r2c,3))
dcube=np.concatenate([(tr['obs'][e][1:,0:3]-tr['obs'][e][:-1,0:3])[held(tr['obs'][e])[:-1]&held(tr['obs'][e])[1:]] for e in range(100)]); deef=np.concatenate([(tr['obs'][e][1:,45:48]-tr['obs'][e][:-1,45:48])[held(tr['obs'][e])[:-1]&held(tr['obs'][e])[1:]] for e in range(100)])
print('held: cube moves with eef, R2',np.round(1-((dcube-deef)**2).sum(0)/((dcube-dcube.mean(0))**2).sum(0),3))
def pert(ob,j,dq=0,dv=0,da_=0,hm=None):
    x=perturb(ob,j,dq,dv) if (dq or dv) else ob.copy()
    if da_: x[:,38+j]+=da_
    if dq and hm is not None and hm.any():
        x[hm,7:10]=ob[hm,7:10]; x[hm,0:3]=ob[hm,0:3]+J[:,j]*dq
        x[hm,3:7]=(Ro.from_rotvec(np.tile(Jw[:,j]*dq,(int(hm.sum()),1)))*Ro.from_quat(ob[hm,3:7])).as_quat()
        fl=(x[hm,3:7]*ob[hm,3:7]).sum(1)<0; tmp=x[hm,3:7]; tmp[fl]*=-1; x[hm,3:7]=tmp
    return x
def K_raw(W,ob):
    hm=held(ob); n=len(ob); K=[np.zeros((n,7,7)) for _ in range(3)]
    for k_,(kw,h) in enumerate((('dq',1e-2),('dv',5e-2),('da_',1.0))):
        for j in range(7): K[k_][:,:,j]=(raw(W,pert(ob,j,hm=hm,**{kw:h}))-raw(W,pert(ob,j,hm=hm,**{kw:-h})))[:,:7]/(2*h)
    return K
LAT=[0,2,4,6];SAG=[1,3,5]
def crit_groups(ob,C,AC,d,W=P):
    Kq,Kv,Ka=K_raw(W,ob); out={'all':[],'lat':[],'sag':[]}; fr=[]
    for i in range(len(ob)):
        for g_,ids in (('all',list(range(7))),('lat',LAT),('sag',SAG)):
            S=np.zeros((7,7)); S[ids,ids]=1
            r=np.array([np.abs(np.linalg.eigvals(closed3(g*S@Kq[i],g*S@Kv[i],g*S@Ka[i],C,AC,d))).max() for g in gs]); ok=r<=1.001; k_=[j for j in range(len(gs)) if ok[j:].all()]; out[g_].append(gs[k_[0]] if k_ else 0)
    return {k:np.array(v) for k,v in out.items()}
print('critical gain on TARGET plant by row group (others zeroed), median / 10th pct / frac stable at 1.0')
CG={}
for nm,ob in SS.items():
    CG[nm]=crit_groups(ob,ctg,acc_tg,3); print(' ',nm,{k:(round(float(np.median(v)),2),round(float(np.percentile(v,10)),2),round(float((v>=1).mean()),2)) for k,v in CG[nm].items()})
for g_ in ('all','lat','sag'):
    v=np.concatenate([CG[n_][g_] for n_ in CG]); print('  pooled',g_,'10th pct',np.percentile(v,10),'-> 6 dB rule',np.percentile(v,10)/2)
print('joint velocity power (demeaned, 0.5-2.5 Hz) target/train ratio by joint, steps 0-100:')
def band(d,eps): 
    x=d['obs'][eps][:,0:100,31:38]; x=x-x.mean(1,keepdims=True); p=(np.abs(rfft(x,axis=1))**2).mean(0); fr=rfftfreq(100,0.05); return p[(fr>=0.5)&(fr<=2.5)].sum(0)
print(np.round(band(tg,list(range(20)))/band(tr,idx),1))
# static hold equilibrium (v=acc=gripper_qvel=0), training held z>0.84
ob=SS['train held']; ob=ob[ob[:,2]>0.84]
def static(W,ob): z=ob.copy(); z[:,31:45]=0; z[:,58:60]=0; return z
z=static(P,ob); a_s=raw(P,z); Kq_=K_raw(P,z)[0]
dz=np.array([J[2]@(-np.linalg.lstsq(Kq_[i],a_s[i,:7],rcond=1e-2)[0]) for i in range(len(z))])
print('static arm action at held states |mean|',np.round(np.abs(a_s[:,:7]).mean(0),2),'a7 static mean',round(float(a_s[:,7].mean()),2),'frac<0',round(float((a_s[:,7]<0).mean()),2),'| eef z velocity dir',round(float((a_s[:,:7]@J[2]).mean()),3),'| Newton dz to equilibrium mm: median',round(float(np.median(dz))*1e3,1),'10-90 pct',np.round(np.percentile(dz,[10,90])*1e3,1))
# time to first lift if rows are scaled (s_lat, s_sag): replay of training approach, speed ratio along the recorded eef direction
def tlift(sl,ss):
    Sv=np.ones(7); Sv[LAT]=sl; Sv[SAG]=ss; T=[]
    for e in range(100):
        if not tr['success'][e]: continue
        t1=int(np.argmax(tr['is_success'][e])); o=tr['obs'][e][:t1]; r=raw(P,o)[:,:7]
        v0=np.clip(r,-1,1)@J.T; v1=1.22*np.clip(r*Sv,-1,1)@J.T; u=v0/(np.linalg.norm(v0,axis=1,keepdims=True)+1e-9)
        T.append((1/np.clip((v1*u).sum(1)/(np.linalg.norm(v0,axis=1)+1e-9),0.05,None)).sum())
    return np.round(np.median(T)),np.round(np.percentile(T,95))
for a_,b_ in ((1,1),(0.175,0.175),(0.3,0.3),(0.42,0.42),(0.3,0.82),(0.175,0.82)): print('  est. steps to lift (lat,sag)',(a_,b_),'median, 95th',tlift(a_,b_))
open('/work/notes.md','a').write('''
## after run 20
- Gripper = integrator of sign(a7), 0.2/step (R2 0.99 both envs, run 17). Held neg a7 runs >=4: train 0/6202, target 33% of 222 (run 18).
- REJECTED vel/acc column attenuation x0.06 (run 19): critical gain 0.20-0.25 vs 0.35 (velocity path is damping); held static action changes.
- ERRORS found: (a) hold rows of runs 9-16,19 used perturb() with a fixed cube while grasped, so they are invalid; approach rows OK. (b) run 16 hold shift estimate assumed chatter mean action = static action: not valid.
- Pre-stated 6 dB rule on all arm rows: s=0.175 (held rows were part of it). Run 20 redoes this with corrected held states, split by lateral (0,2,4,6)/sagittal (1,3,5) rows.
''')
```