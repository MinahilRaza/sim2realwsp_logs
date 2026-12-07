HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm's velocity response is only ≈0.62× of training for the same commands (2-step dead time, half stiffness), so the cue fires too early and the coordination breaks.

The linear finger regression underestimates the closing speed, but the raw step response is well explained by robosuite's gripper mechanism: a position target that moves 0.004 m per step in the commanded direction (sign of a[7]) with the finger tracking it at a rate of ~0.35 per step (lag ≈ 2 steps, terminal speed 0.078 m/s), which I will use instead. I now assemble the surrogate (fitted joint plant per environment, verified FK and observation model, finger model) and validate it by rolling the ORIGINAL policy from the 20 recorded initial states in both plant models: it should reproduce the recorded approach — the step and hand height of the sustained close command in training (≈5.7 cm above the carton) and the premature close in the target (7–14 cm) — and track the recorded eef path reasonably until the grasp.

```python
class Surrogate:
    def __init__(self, ir, Wpol, max_T=200):
        self.ir=ir; self.W=Wpol; self.T=max_T
    def obs(self, q, v, vprev, f, fv, milk_pos, milk_quat, milk_prev_pos, milk_prev_quat, first):
        o=np.zeros(64); Tfl=fk_flange(q); Rf=Tfl[:3,:3]
        eef = Tfl[:3,3]+BASE+Rf@TOOL
        Re = Rf@Roff; qe = R_to_quat(Re); 
        if qe[0]<0: qe=-qe
        qs = R_to_quat(Rf@Roff_site); 
        if qs[3]<0: qs=-qs
        if not first:
            o[0:3]=Re.T@(milk_prev_pos-eef); qr=qmul(qinv(qe), milk_prev_quat); 
            if qr[3]<0: qr=-qr
            o[3:7]=qr
        o[7:10]=milk_pos; o[10:14]=milk_quat; o[14:21]=q; o[21:28]=np.cos(q); o[28:35]=np.sin(q); o[35:42]=v; o[42:49]=0.689*(v-vprev)/0.05
        o[49:52]=eef; o[52:56]=qe; o[56:60]=qs; o[60]=f; o[61]=-f; o[62]=fv; o[63]=-fv
        return o, eef
    def run(self, obs0, T=None, hook=None):
        T = T or self.T
        q=obs0[14:21].copy(); v=np.zeros(7); vprev=np.zeros(7); f=0.020833; p=0.020833; fv=0.0
        milk_pos=obs0[7:10].copy(); milk_quat=obs0[10:14].copy(); mprev=milk_pos.copy(); mqprev=milk_quat.copy()
        A=np.zeros((T+8,7)); O=np.zeros((T,64)); ACT=np.zeros((T,8)); EEF=np.zeros((T,3)); K=self.ir.shape[1]-1
        for t in range(T):
            o,eef=self.obs(q,v,vprev,f,fv,milk_pos,milk_quat,mprev,mqprev,t==0)
            a=policy_act(self.W, o[None])[0]; O[t]=o; ACT[t]=a; EEF[t]=eef
            A[t+8]=a[:7]
            # plant
            inp=sum(self.ir[:,1+k]*A[t+8-k] for k in range(K))
            vn=self.ir[:,0]*v+inp; qn=q+0.05*(v+vn)/2
            # fingers
            s=np.sign(a[7]) if abs(a[7])>1e-6 else 0.0
            p=np.clip(p-0.004*s,0,0.04); fn=f+0.35*(p-f); fvn=0.87*(fn-f)/0.05
            vprev=v; v=vn; q=qn; f=fn; fv=fvn; mprev=milk_pos.copy(); mqprev=milk_quat.copy()
        return O, ACT, EEF
BASE=sol[:3]; TOOL=sol[3:]
def close_stats(O, ACT):
    a7=ACT[:,7]; pos=(a7>0).astype(int); run=np.convolve(pos,np.ones(5,int),'valid'); tsc=int(np.argmax(run==5)) if (run==5).any() else -1
    if tsc<0: return tsc, np.nan, np.nan, np.nan
    dz=O[tsc,51]-O[tsc,9]; dxy=np.linalg.norm(O[tsc,49:51]-O[tsc,7:9]); return tsc, dz, dxy, O[tsc,60]
S_tr = Surrogate(ir_tr, W); S_tg = Surrogate(ir_tg, W)
print('ep | recorded train (t_close,dz,dxy) | surrogate train | recorded target | surrogate target | eef path err (train/target, m, to min(t_close))')
for e in range(20):
    O1,A1,E1 = S_tr.run(tr['obs'][e,0]); O2,A2,E2 = S_tg.run(tg['obs'][e,0])
    c1=close_stats(O1,A1); c2=close_stats(O2,A2)
    n1=max(min(int(dtr.t_close[e]), c1[0] if c1[0]>0 else 200),10); n2=max(min(int(dtg.t_close[e]), c2[0] if c2[0]>0 else 200),10)
    err1=np.linalg.norm(E1[:n1]-tr['obs'][e,:n1,49:52],axis=1).mean(); err2=np.linalg.norm(E2[:n2]-tg['obs'][e,:n2,49:52],axis=1).mean()
    print(f"{e:2d} | {int(dtr.t_close[e]):3d} {dtr.dz_close[e]:.3f} {dtr.dxy_close[e]:.3f} | {c1[0]:3d} {c1[1]:.3f} {c1[2]:.3f} | {int(dtg.t_close[e]):3d} {dtg.dz_close[e]:.3f} {dtg.dxy_close[e]:.3f} | {c2[0]:3d} {c2[1]:.3f} {c2[2]:.3f} | {err1:.3f} {err2:.3f}")
```