HYPOTHESIS: The 3-step action delay (with kp about 37.5 instead of 50) pushes the lateral joint group (0,2,4,6) into a slow 12–18-step limit cycle with saturated actions, which I believe also makes the gripper command fire early and off-centre. That last link is not yet tested.

The output of run 9 did not reach me, so I use none of its numbers and re-run it below; no edit has been saved yet. Re-reading my own tables, some of my earlier statements were too strong: train loops have rho of 1.00–1.68 at single states (median 1.13 near and 1.18 grasped) and chatter in hold with a period of about 2 steps, so rho>1 by itself does not explain failure. What separates the target is the slow mode with large amplitude. Also, the 0.15–0.22 rms figure for the scaled commands is plain arithmetic (0.25× on the same observations), and the in-plane rho of 1.000 partly reflects masking saturated joints. I also picked g_lat≈0.25 after seeing the tables; a pre-stated gain-margin rule gives g = 0.5·0.365/eig = 0.29, 0.22 and 0.34 for the lateral maximum eigenvalues 0.64, 0.84 and 0.54, so 0.25 sits inside that range and I keep it as a design value. The new causal test smooths only the lateral joints of the recorded target episodes (a centred 17-step mean, with eef, quaternions and gripper-to-cube recomputed by FK) and asks whether a7's first sustained close moves back to a train-like dz near −1 cm; if it stays near −4.7 cm and 4.3 cm off-centre, the wobble is not what triggers the gripper, and I need another cause. Matched train episodes go through the same smoothing as a control, and I write the notes file now.

```python
import numpy as np, pandas as pd, os
LAT=[0,2,4,6]; INP=[1,3,5]
# ---- (a) run-9 items, recomputed because its output was not seen
cells=[(e,t) for e in range(0,100,3) for t in [50,60,70,80,86]]
Dm=np.mean([dobs_dq(OTa[e,t],False)[:,INP] for e,t in cells],0)
def rho_lead(K,out,D,gl,gi,tau_in,kp=37.5,delay=3):
    Kq=K[:7]@D; Kv=K[:7,F['joint_vel']].copy(); Ka=K[:7,F['joint_acc']]; Kv[:,INP]+=tau_in*(K[:7]@Dm)
    g=np.ones(7); g[LAT]=gl; g[INP]=gi; G=np.diag(g*(np.abs(g*out[:7])<1)); ba,bv=plant(kp); I=np.eye(7)
    As=np.zeros((21,21)); As[:7,:7]=I; As[:7,7:14]=bv[0]*I; As[7:14,7:14]=bv[1]*I; As[14:,7:14]=bv[2]*I
    Bs=np.vstack([ba[0]*I,ba[1]*I,ba[2]*I]); Kf=np.hstack([G@Kq,G@Kv,G@Ka]); N=21+7*delay
    A_=np.zeros((N,N)); A_[:21,:21]=As; A_[:21,21:28]=Bs
    for i in range(delay-1): A_[21+7*i:28+7*i,28+7*i:35+7*i]=I
    A_[21+7*(delay-1):,:21]=Kf
    return np.abs(np.linalg.eigvals(A_)).max()
rows=[]
for gl,gi,tau in [(0.25,1,0.0),(0.25,1,0.15),(0.25,0.7,0.15)]:
    for p in KQ:
        r=[rho_lead(*c[:3],gl,gi,tau) for c in cache if c[3]==p]; rows.append((gl,gi,tau,p,round(np.median(r),3),round(np.percentile(r,90),3)))
print(pd.DataFrame(rows,columns=['g_lat','g_inp','tau_in','phase','rho50','rho90']).to_string())
print('design rule g=0.5*0.365/eig for lateral eig 0.64/0.84/0.54:',[round(0.5*0.365/x,2) for x in (0.64,0.84,0.54)])
# ---- (b) causal test: lateral wobble removed from the observations (FK-consistent), then read a7
Rel={}
for k_ in ['eef_quat','eef_quat_site']:
    U,_,Vt=np.linalg.svd(Rrel[k_]); Rel[k_]=U@Vt
print('check g2c = cube - eef, max abs err', np.abs(OGa[:,:,F['gripper_to_cube_pos']]-(OGa[:,:,F['cube_pos']]-OGa[:,:,F['eef_pos']])).max())
def smooth_rows(X,w=17):
    k=np.ones(w); den=np.convolve(np.ones(len(X)),k,'same')[:,None]
    return np.apply_along_axis(lambda c: np.convolve(c,k,'same'),0,X)/den
def wobble_free(o):
    S=o.copy(); q=o[:,F['joint_pos']].copy(); v=o[:,F['joint_vel']].copy(); a=o[:,F['joint_acc']].copy()
    q[:,LAT]=smooth_rows(o[:,F['joint_pos']])[:,LAT]; v[:,LAT]=smooth_rows(o[:,F['joint_vel']])[:,LAT]; a[:,LAT]=smooth_rows(o[:,F['joint_acc']])[:,LAT]
    S[:,F['joint_pos']]=q; S[:,F['joint_pos_cos']]=np.cos(q); S[:,F['joint_pos_sin']]=np.sin(q); S[:,F['joint_vel']]=v; S[:,F['joint_acc']]=a
    for t in range(len(o)):
        T=fk(q[t]); p=base+T[:3,3]+toff*T[:3,2]; S[t,F['eef_pos']]=p; S[t,F['gripper_to_cube_pos']]=o[t,F['cube_pos']]-p
        for k_ in ['eef_quat','eef_quat_site']:
            qq=Rot.from_matrix(T[:3,:3]@Rel[k_]).as_quat(); S[t,F[k_]]=qq if qq@o[t,F[k_]]>0 else -qq
    return S
T0=200
def ev(O,a7):
    rows=[]
    for e in range(len(O)):
        s=a7[e]>0; t=next((t for t in range(40,T0-5) if s[t:t+3].all()),None)
        if t is None: rows.append((np.nan,)*4); continue
        g=O[e,t,F['gripper_to_cube_pos']]; rows.append((t,g[2],np.linalg.norm(g[:2]),O[e,t,47]))
    return np.array(rows,float)
def a7_of(O): return np.asarray(policy_forward(W,O.reshape(-1,60))[-1],float).reshape(O.shape[:2]+(8,))[:,:,7]
for nm,O in [('target',OGa[:,:T0]),('train matched',OTa[idx][:,:T0])]:
    S=np.array([wobble_free(O[e]) for e in range(len(O))]); a0=a7_of(O); a1=a7_of(S); r0=ev(O,a0); r1=ev(O,a1)
    print(nm,'raw      first close: t %.0f dz %.4f offset %.4f eefz %.4f (n %d)'%tuple(list(np.nanmedian(r0,0))+[int(np.isfinite(r0[:,0]).sum())]))
    print(nm,'smoothed first close: t %.0f dz %.4f offset %.4f eefz %.4f (n %d)'%tuple(list(np.nanmedian(r1,0))+[int(np.isfinite(r1[:,0]).sum())]))
    print('   frac of t20-80 with a7>0: raw %.3f smoothed %.3f; a7 sign flips per step in t20-80: raw %.3f smoothed %.3f'%((a0[:,20:80]>0).mean(),(a1[:,20:80]>0).mean(),(np.diff(np.sign(a0[:,20:80]),axis=1)!=0).mean(),(np.diff(np.sign(a1[:,20:80]),axis=1)!=0).mean()))
open('/work/notes.md','w').write('''# NOTES
Diagnosis so far: target = 3-step action delay (lag fit R2 1.000 at lag3 vs 0 in train; no motion until t=3) and kp 37.5 vs 50 (first-response ratio 0.785).
Lateral joint group (0,2,4,6) limit-cycles in target, period 12-18 steps. Linear loop model: lateral block rho90 1.17-1.22 at gain 1, 0.97 at 0.2-0.3; in-plane block ~1.000 (partly by masking saturated joints).
CORRECTIONS: train rho is 1.0-1.68 at single states (median 1.13 near, 1.18 grasped) and train hold chatters with period ~2, so rho>1 alone is NOT the failure criterion; the slow mode amplitude is. Rms reduction on recorded obs is arithmetic, not evidence.
Candidates: (A) scale W2/b2 rows 0,2,4,6 by ~0.25 (gain-margin rule 0.22-0.34); (B) A + W0 anticipation of in-plane motion (tau 0.15 s); status: nothing saved yet.
''')
```