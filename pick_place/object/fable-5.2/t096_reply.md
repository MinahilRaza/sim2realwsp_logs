HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

The last run timed out (18 long rollouts in one block) and the kernel restarted, so all variables are gone; the saved edit on disk is still C3. I will rebuild the toolkit in one self-contained block: data loading, forward kinematics with re-fitted offsets, the fitted joint and finger response models, the observation synthesiser, the rollout function, and both gate constructors. Unit mean activations are recomputed over all recorded observations. I will time a single rollout so later evaluations stay well inside the limit, and check that the rebuilt pieces reproduce earlier numbers (FK error about 0.4 mm, joint coefficients about 0.0025 and 0.034, the saved C3 reading weights). Nothing is saved in this run.

```python
import numpy as np, pandas as pd, time, os
from scipy.spatial.transform import Rotation as Rot
tr=dict(np.load('/data/train_rollouts.npz',allow_pickle=True)); tg=dict(np.load('/data/target_rollouts.npz',allow_pickle=True))
print('NORM keys',list(NORM.keys()) if isinstance(NORM,dict) else type(NORM))
mean=np.asarray(NORM['obs_mean'],dtype=np.float64); stdv=np.sqrt(np.asarray(NORM['obs_var'],dtype=np.float64)+float(NORM['epsilon']))
Z_FLOOR=0.8; TOP_RATIO=52.0/27.0
DH=[(0.0,0.333,0.0),(0.0,0.0,-np.pi/2),(0.0,0.316,np.pi/2),(0.0825,0.0,np.pi/2),(-0.0825,0.384,-np.pi/2),(0.0,0.0,np.pi/2),(0.088,0.0,np.pi/2)]
def fk_flange(q):
    q=np.atleast_2d(q); N=q.shape[0]; T=np.tile(np.eye(4),(N,1,1))
    for i,(a,d,al) in enumerate(DH):
        th=q[:,i]; ct,st=np.cos(th),np.sin(th); ca,sa=np.cos(al),np.sin(al)
        A=np.zeros((N,4,4)); A[:,0,0]=ct; A[:,0,1]=-st; A[:,0,3]=a
        A[:,1,0]=st*ca; A[:,1,1]=ct*ca; A[:,1,2]=-sa; A[:,1,3]=-d*sa
        A[:,2,0]=st*sa; A[:,2,1]=ct*sa; A[:,2,2]=ca; A[:,2,3]=d*ca; A[:,3,3]=1
        T=T@A
    return T[:,:3,:3],T[:,:3,3]
o_fit=np.concatenate([tr['obs'].reshape(-1,64)[::13],tg['obs'].reshape(-1,64)[::13]]).astype(np.float64)
R7_,p7_=fk_flange(o_fit[:,14:21])
A_=np.concatenate([np.tile(np.eye(3),(len(R7_),1,1)),R7_],2).reshape(-1,6); sol_=np.linalg.lstsq(A_,(o_fit[:,49:52]-p7_).reshape(-1),rcond=None)[0]
base_off=sol_[:3]; tool_off=sol_[3:]
def fk_site(q):
    R7,p7=fk_flange(q); return R7,base_off+p7+R7@tool_off
def quat_to_R(q):
    x,y,z,w=q[...,0],q[...,1],q[...,2],q[...,3]; R=np.empty(q.shape[:-1]+(3,3))
    R[...,0,0]=1-2*(y*y+z*z); R[...,0,1]=2*(x*y-z*w); R[...,0,2]=2*(x*z+y*w)
    R[...,1,0]=2*(x*y+z*w); R[...,1,1]=1-2*(x*x+z*z); R[...,1,2]=2*(y*z-x*w)
    R[...,2,0]=2*(x*z-y*w); R[...,2,1]=2*(y*z+x*w); R[...,2,2]=1-2*(x*x+y*y)
    return R
def qmul(a,b):
    x1,y1,z1,w1=a[...,0],a[...,1],a[...,2],a[...,3]; x2,y2,z2,w2=b[...,0],b[...,1],b[...,2],b[...,3]
    return np.stack([w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2, w1*w2-x1*x2-y1*y2-z1*z2],-1)
def qinv(a): return a*np.array([-1,-1,-1,1.0])
def quat_tilt(q):
    x,y=q[...,0],q[...,1]; return np.degrees(np.arccos(np.clip(1-2*(x*x+y*y),-1,1)))
def horiz_geom(o):
    R=quat_to_R(o[:,52:56]); zax=R[:,:,2]; yax=R[:,:,1]
    f=zax.copy(); f[:,2]=0; f/=np.linalg.norm(f,axis=1,keepdims=True); l=yax.copy(); l[:,2]=0; l/=np.linalg.norm(l,axis=1,keepdims=True)
    dvec=o[:,7:10]-o[:,49:52]; return (dvec*f).sum(1),(dvec*l).sum(1),np.degrees(np.arccos(np.clip(-zax[:,2],-1,1))),f
Rfk_,pfk_=fk_site(o_fit[:,14:21]); print('base_off',base_off,'tool_off',tool_off,'| FK pos err max (mm)',np.abs(pfk_-o_fit[:,49:52]).max()*1000)
def fit_Roff(sl):
    Roff=np.einsum('nji,njk->nik',Rfk_,quat_to_R(o_fit[:,sl])).mean(0); U,S,Vt=np.linalg.svd(Roff); return U@Vt
Roff_e=fit_Roff(slice(52,56)); Roff_s=fit_Roff(slice(56,60))
def _fm(d,e):
    p=d['obs'][e][:,7:10]; m=np.where(np.linalg.norm(p[6:]-p[5],axis=1)>0.002)[0]; return int(m[0])+6 if len(m) else 499
FM={'tr':np.array([_fm(tr,e) for e in range(100)]),'tg':np.array([_fm(tg,e) for e in range(20)])}
def first_move(d,e): return int(FM['tr' if d is tr else 'tg'][e])
def recon_c(a7):
    c=np.zeros(len(a7)+1)
    for t in range(len(a7)): c[t+1]=np.clip(c[t]+0.2*np.sign(a7[t]),-1,1)
    return c
def first_close_step(d,e,tmin=12):
    idx=np.where(d['actions'][e][tmin:,7]>0)[0]; return int(idx[0])+tmin if len(idx) else None
# joint and finger response models fitted on pre-contact TRAIN data
Q_,QD_,A__,Qn_,QDn_,QAn_,FRr=[],[],[],[],[],[],[]
for e in range(100):
    fm=first_move(tr,e); o=tr['obs'][e].astype(np.float64); a=np.clip(tr['actions'][e].astype(np.float64),-1,1); t=np.arange(1,max(fm-2,2))
    Q_.append(o[t,14:21]);QD_.append(o[t,35:42]);A__.append(a[t,:7]);Qn_.append(o[t+1,14:21]);QDn_.append(o[t+1,35:42]);QAn_.append(o[t+1,42:49])
    c=recon_c(tr['actions'][e][:,7].astype(np.float64)); FRr.append(np.stack([0.5*(o[t,60]-o[t,61]),0.5*(o[t,62]-o[t,63]),c[t+1],np.ones(len(t)),0.5*(o[t+1,60]-o[t+1,61]),0.5*(o[t+1,62]-o[t+1,63])],1))
Q_,QD_,A__,Qn_,QDn_,QAn_=[np.concatenate(v) for v in (Q_,QD_,A__,Qn_,QDn_,QAn_)]; FRr=np.concatenate(FRr)
CDQ=np.zeros((7,2)); CQD=np.zeros((7,2)); CQA=np.zeros((7,2))
for j in range(7):
    X_=np.stack([A__[:,j],QD_[:,j]],1)
    CDQ[j]=np.linalg.lstsq(X_,Qn_[:,j]-Q_[:,j],rcond=None)[0]; CQD[j]=np.linalg.lstsq(X_,QDn_[:,j],rcond=None)[0]; CQA[j]=np.linalg.lstsq(X_,QAn_[:,j],rcond=None)[0]
cf_q=np.linalg.lstsq(FRr[:,:4],FRr[:,4],rcond=None)[0]; cf_v=np.linalg.lstsq(FRr[:,:4],FRr[:,5],rcond=None)[0]
print('joint model dq coef (a,qd):',np.round(CDQ[:3],5).tolist(),'| finger model',np.round(cf_q,5))
def synth_obs(q,qd,qa,f,fv,milk_p,milk_q,prev_Re,prev_pe,prev_qe):
    N=q.shape[0]; ob=np.zeros((N,64)); Rf,pe=fk_site(q)
    qe=Rot.from_matrix(Rf@Roff_e).as_quat(); qe=qe*np.where(qe[:,0:1]<0,-1,1)
    qs=Rot.from_matrix(Rf@Roff_s).as_quat(); qs=qs*np.where(qs[:,3:4]<0,-1,1)
    ob[:,0:3]=np.einsum('nji,nj->ni',prev_Re,milk_p-prev_pe)
    qr=qmul(qinv(prev_qe),milk_q); ob[:,3:7]=qr*np.where(qr[:,3:4]<0,-1,1)
    ob[:,7:10]=milk_p; ob[:,10:14]=milk_q; ob[:,14:21]=q; ob[:,21:28]=np.cos(q); ob[:,28:35]=np.sin(q); ob[:,35:42]=qd; ob[:,42:49]=qa
    ob[:,49:52]=pe; ob[:,52:56]=qe; ob[:,56:60]=qs; ob[:,60]=f; ob[:,61]=-f; ob[:,62]=fv; ob[:,63]=-fv
    return ob,quat_to_R(qe),pe,qe
def kin_rollout2(W,d,eps,t0s,T=60,milk_z=None):
    eps=list(eps); t0s=np.asarray(t0s); N=len(eps)
    O0=np.stack([d['obs'][e][t].astype(np.float64) for e,t in zip(eps,t0s)]); Om=np.stack([d['obs'][e][t-1].astype(np.float64) for e,t in zip(eps,t0s)])
    q=O0[:,14:21].copy(); qd=O0[:,35:42].copy(); qa=O0[:,42:49].copy(); f=0.5*(O0[:,60]-O0[:,61]); fv=0.5*(O0[:,62]-O0[:,63])
    milk_p=np.stack([d['obs'][e][5,7:10].astype(np.float64) for e in eps]); milk_q=np.stack([d['obs'][e][5,10:14].astype(np.float64) for e in eps])
    if milk_z is not None: milk_p[:,2]=milk_z
    c=np.array([recon_c(d['actions'][e][:t,7].astype(np.float64))[-1] for e,t in zip(eps,t0s)])
    prev_Re=quat_to_R(Om[:,52:56]); prev_pe=Om[:,49:52].copy(); prev_qe=Om[:,52:56].copy()
    OB=np.zeros((N,T,64)); AC=np.zeros((N,T,8)); CC=np.zeros((N,T)); RW=np.zeros((N,T,8))
    for t in range(T):
        ob,Re,pe,qe=synth_obs(q,qd,qa,f,fv,milk_p,milk_q,prev_Re,prev_pe,prev_qe)
        raw=np.asarray(policy_forward(W,ob)[5],dtype=np.float64); a=np.clip(raw,-1,1)
        OB[:,t]=ob; AC[:,t]=a; CC[:,t]=c; RW[:,t]=raw
        q=q+CDQ[:,0]*a[:,:7]+CDQ[:,1]*qd; qd_new=CQD[:,0]*a[:,:7]+CQD[:,1]*qd; qa=CQA[:,0]*a[:,:7]+CQA[:,1]*qd; qd=qd_new
        c=np.clip(c+0.2*np.sign(a[:,7]),-1,1); Xf_=np.stack([f,fv,c,np.ones(N)],1); f_new=np.clip(Xf_@cf_q,0.0,0.04); fv=Xf_@cf_v; f=f_new
        prev_Re,prev_pe,prev_qe=Re,pe,qe
    return {'obs':OB,'act':AC,'c':CC,'raw':RW}
def W_copy(): return {n:load_original(n).astype(np.float64).copy() for n in NAMES}
Worig=W_copy(); Wc3={n:np.asarray(load(n),dtype=np.float64) for n in NAMES}
ALLOBS=np.concatenate([tr['obs'].reshape(-1,64),tg['obs'].reshape(-1,64)]).astype(np.float64)
_f=policy_forward(Worig,ALLOBS); m0=np.asarray(_f[2]).mean(0); m1=np.asarray(_f[4]).mean(0)
print('m0[229] %.4f m0[75] %.4f m1[190] %.4f'%(m0[229],m0[75],m1[190]))
def cand_C(d0=0.011,kappa=250.0,a=1.5,c=10.0,u0=229,u1=190):
    Wn=W_copy(); Wn['b1']=Wn['b1']+Wn['W1'][:,u0]*m0[u0]; Wn['b2']=Wn['b2']+Wn['W2'][:,u1]*m1[u1]
    Wn['W0'][u0,:]=0.0; Wn['W0'][u0,51]=kappa*stdv[51]; Wn['W0'][u0,9]=-kappa*TOP_RATIO*stdv[9]
    Wn['b0'][u0]=kappa*(mean[51]-TOP_RATIO*mean[9]-Z_FLOOR*(1-TOP_RATIO)+d0)
    Wn['W1'][:,u0]=0.0; Wn['W1'][u1,:]=0.0; Wn['W1'][u1,u0]=a; Wn['b1'][u1]=a
    Wn['W2'][:,u1]=0.0; Wn['W2'][7,u1]=-c
    return Wn
def cand_D(d0=0.013,f_safe=0.035,kappa=250.0,kappa_f=500.0,a=2.0,c=10.0,u0=229,u2=75,u1=190):
    Wn=W_copy(); Wn['b1']=Wn['b1']+Wn['W1'][:,u0]*m0[u0]+Wn['W1'][:,u2]*m0[u2]; Wn['b2']=Wn['b2']+Wn['W2'][:,u1]*m1[u1]
    Wn['W0'][u0,:]=0.0; Wn['W0'][u0,51]=kappa*stdv[51]; Wn['W0'][u0,9]=-kappa*TOP_RATIO*stdv[9]
    Wn['b0'][u0]=kappa*(mean[51]-TOP_RATIO*mean[9]-Z_FLOOR*(1-TOP_RATIO)+d0)
    Wn['W0'][u2,:]=0.0; Wn['W0'][u2,60]=-0.5*kappa_f*stdv[60]; Wn['W0'][u2,61]=0.5*kappa_f*stdv[61]
    Wn['b0'][u2]=kappa_f*(f_safe-0.5*(mean[60]-mean[61]))
    Wn['W1'][:,u0]=0.0; Wn['W1'][:,u2]=0.0; Wn['W1'][u1,:]=0.0; Wn['W1'][u1,u0]=a; Wn['W1'][u1,u2]=a; Wn['b1'][u1]=-a
    Wn['W2'][:,u1]=0.0; Wn['W2'][7,u1]=-0.5*c; Wn['b2'][7]=Wn['b2'][7]-0.5*c
    return Wn
Cchk=cand_C(); print('saved C3 vs rebuilt cand_C: max abs diff per tensor',{n:float(np.abs(Cchk[n]-Wc3[n]).max()) for n in NAMES if n in Wc3 and Cchk[n].shape==Wc3[n].shape})
MZ_T=float(np.median(tg['obs'][:,5,9])); print('target carton rest z',MZ_T)
t_=time.time(); _r=kin_rollout2(Worig,tr,range(100),np.full(100,30),T=20); print('time for 100 episodes x 20 steps: %.1f s'%(time.time()-t_))
```