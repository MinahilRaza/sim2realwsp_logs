HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). During the saturated reach, robot0's joints cruise about 1.8× faster. The policy's position-driven braking (joint-1 command falling below 1 as the handle gets near) then starts from too high a speed on an underdamped arm. Joint 1 overshoots and reverses (v → −0.09 rad/s), and robot0 keeps jittering at 1.4× the trained joint speed through the grasp phase (speed norm 0.25–0.30 vs 0.21).

The recordings show the trained policy brakes actively. In training, joint 1's command falls from 3.5 to below 1 by step 32 as d0 shrinks to about 4 cm, and the joint decelerates smoothly to near zero. In the target the same braking starts earlier (z < 1.6 by step 20) but at 0.29 rad/s; the joint then reverses and robot0 settles about 1 cm farther from its handle (d0 0.047 vs 0.035 at step 40–56). Restoring damping should therefore matter most in the unsaturated braking and grasp phases, where an output-side correction is not clipped away. Before engineering weights for it, I'll test the concept in the reach model by wrapping the policy's output, not editing weights. I'll compare (i) an idealised correction a′ = 0.85·clip(z) − 1.93·v, which cannot be built into this architecture but shows the best case, and (ii) the realizable form a′ = clip(0.85·z − 1.93·v). If (ii) recovers most of (i)'s improvement in robot0's path deviation and settling distance, an output damping pathway is worth implementing.

```python
def sim_batch_f(actfn, O0, zetas, nsteps=25):
    N=O0.shape[0]; o=O0.astype(np.float64).copy()
    Es=[disc(50,zetas[0]),disc(50,zetas[1])]
    q=[o[:,19:26].copy(),o[:,69:76].copy()]; v=[o[:,40:47].copy(),o[:,90:97].copy()]; gs=[o[:,65:69].copy(),o[:,115:119].copy()]
    prev=[o[:,57:61].copy(),o[:,107:111].copy()]
    OBS=[];ACT=[]
    for t in range(nsteps):
        OBS.append(o.copy()); a=actfn(o); ACT.append(a); o=o.copy()
        for arm in [0,1]:
            off=0 if arm==0 else 50; E=Es[arm]; aa=a[:,0:7] if arm==0 else a[:,8:15]; ga=a[:,7:8] if arm==0 else a[:,15:16]
            g=q[arm]+0.05*aa
            qn=E[0,0]*q[arm]+E[0,1]*v[arm]+E[0,2]*g; vn=E[1,0]*q[arm]+E[1,1]*v[arm]+E[1,2]*g
            acc=50*(g-qn)-2*np.sqrt(50)*zetas[arm]*vn; q[arm]=qn; v[arm]=vn
            gs[arm]=np.concatenate([gs[arm],ga,np.ones((N,1))],1)@fits[('grip','train',arm)]
            pos,Rw=fk_pos_rot(arm,qn)
            qa=R.from_matrix(np.einsum('nij,jk->nik',Rw,fits[(arm,'eef_quat')])).as_quat(); flip=(qa*prev[arm]).sum(1)<0; qa[flip]*=-1; prev[arm]=qa
            qs=R.from_matrix(np.einsum('nij,jk->nik',Rw,fits[(arm,'eef_quat_site')])).as_quat(); qs[qs[:,3]<0]*=-1
            o[:,19+off:26+off]=qn; o[:,26+off:33+off]=np.cos(qn); o[:,33+off:40+off]=np.sin(qn); o[:,40+off:47+off]=vn; o[:,47+off:54+off]=acc
            o[:,54+off:57+off]=pos; o[:,57+off:61+off]=qa; o[:,61+off:65+off]=qs; o[:,65+off:69+off]=gs[arm]
            if arm==0: o[:,13:16]=o[:,7:10]-pos
            else: o[:,16:19]=o[:,10:13]-pos
    return np.array(OBS).transpose(1,0,2), np.array(ACT).transpose(1,0,2)
def zfun(W,o):
    x,p0,h0,p1,h1,out=[np.asarray(z) for z in policy_forward(W,o)]
    return h1@np.asarray(W['W2']).T+np.asarray(W['b2'])
def ideal(o, s=0.851, c=-1.93):
    z=zfun(W0,o); a=np.clip(z,-1,1); a[:,0:7]=np.clip(s*a[:,0:7]+c*o[:,40:47],-1,1); return a
def realiz(o, s=0.851, c=-1.93):
    z=zfun(W0,o); a=np.clip(z,-1,1); a[:,0:7]=np.clip(s*z[:,0:7]+c*o[:,40:47],-1,1); return a
NS=40
REF_O,REF_A=sim_batch_f(lambda o: np.clip(zfun(W0,o),-1,1),O0_all,(1.05,1.05),NS)
def metrics2(SO,name):
    dev0=np.linalg.norm(SO[:,:,54:57]-REF_O[:,:,54:57],axis=2); dev1=np.linalg.norm(SO[:,:,104:107]-REF_O[:,:,104:107],axis=2)
    d0=np.linalg.norm(SO[:,:,13:16],axis=2); sp0=np.linalg.norm(SO[:,:,40:47],axis=2)
    print('%-26s r0 dev mm @10/20/30/39: %5.1f %5.1f %5.1f %5.1f | r1 dev@39 %5.1f | r0 peak spd %.3f, spd 30-39 %.3f | d0@20/30/39 %.3f %.3f %.3f'%(
        name,*(dev0[:,[10,20,30,39]].mean(0)*1000),dev1[:,39].mean()*1000,sp0.max(1).mean(),sp0[:,30:].mean(),*d0[:,[20,30,39]].mean(0)))
metrics2(REF_O,'ref train dyn')
for nm,f in [('orig tgt',lambda o: np.clip(zfun(W0,o),-1,1)),('ideal tgt',ideal),('realizable tgt',realiz)]:
    SO,SA=sim_batch_f(f,O0_all,(0.525,1.05),NS); metrics2(SO,nm)
```