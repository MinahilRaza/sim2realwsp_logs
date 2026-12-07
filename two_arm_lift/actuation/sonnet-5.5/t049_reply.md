HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on joints 0–3 and 5, while wrist joints 4 and 6 lose less. As a result robot0 overshoots its handle and the grasp fails.

The stored objects are what I need:
- O0_all holds the first observations of all 100 training episodes.
- REF_O / REF_A are 40‑step model rollouts of the original policy, used as the "intended" reference.
- The global `W0` is a weight dict that the earlier helpers used as the base; I will confirm it equals the original.

I will now write a per‑joint version of the reach model, with one discretised impedance matrix per joint. I will rebuild the training reference with the per‑joint training zetas. Then I will score, in the target per‑joint model:
- the original policy;
- the saved G1 weights, via the actual forward pass;
- the G1 functional form;
- G1 with wrist gains, i.e. s and c for joints 4 and 6 taken from their zeta pairs.

If the wrist‑corrected variant tracks the training reference at least as closely as G1, I will use per‑joint gains. If the two are indistinguishable, the uniform gain is sufficient. The model has no contact, so it scores only the first 40 steps: reach and approach.

```python
print('W0 global is original:', all(np.array_equal(np.asarray(W0[n]), load_original(n)) for n in NAMES), '| Wbase original:', all(np.array_equal(np.asarray(Wbase[n]), load_original(n)) for n in NAMES))
ZTR0 = np.array([1.02,1.01,1.07,1.05,1.30,1.04,1.45]); ZTG0 = np.array([0.52,0.51,0.59,0.53,0.94,0.52,1.11])
ZR1 = np.array([1.01,1.02,1.06,1.03,1.18,1.17,1.28])
def sim_pj(actfn, O0, z0, z1, nsteps=40):
    N=O0.shape[0]; o=O0.astype(np.float64).copy(); zs=[np.asarray(z0,float),np.asarray(z1,float)]
    Es=[np.stack([disc(50,zz) for zz in zs[0]],-1), np.stack([disc(50,zz) for zz in zs[1]],-1)]
    q=[o[:,19:26].copy(),o[:,69:76].copy()]; v=[o[:,40:47].copy(),o[:,90:97].copy()]; gs=[o[:,65:69].copy(),o[:,115:119].copy()]
    prev=[o[:,57:61].copy(),o[:,107:111].copy()]; OBS=[];ACT=[]
    for t in range(nsteps):
        OBS.append(o.copy()); a=actfn(o); ACT.append(a); o=o.copy()
        for arm in [0,1]:
            off=0 if arm==0 else 50; E=Es[arm]; aa=a[:,0:7] if arm==0 else a[:,8:15]; ga=a[:,7:8] if arm==0 else a[:,15:16]
            g=q[arm]+0.05*aa
            qn=E[0,0]*q[arm]+E[0,1]*v[arm]+E[0,2]*g; vn=E[1,0]*q[arm]+E[1,1]*v[arm]+E[1,2]*g
            acc=50*(g-qn)-2*np.sqrt(50)*zs[arm]*vn; q[arm]=qn; v[arm]=vn
            gs[arm]=np.concatenate([gs[arm],ga,np.ones((N,1))],1)@fits[('grip','train',arm)]
            pos,Rw=fk_pos_rot(arm,qn)
            qa=R.from_matrix(np.einsum('nij,jk->nik',Rw,fits[(arm,'eef_quat')])).as_quat(); flip=(qa*prev[arm]).sum(1)<0; qa[flip]*=-1; prev[arm]=qa
            qs_=R.from_matrix(np.einsum('nij,jk->nik',Rw,fits[(arm,'eef_quat_site')])).as_quat(); qs_[qs_[:,3]<0]*=-1
            o[:,19+off:26+off]=qn; o[:,26+off:33+off]=np.cos(qn); o[:,33+off:40+off]=np.sin(qn); o[:,40+off:47+off]=vn; o[:,47+off:54+off]=acc
            o[:,54+off:57+off]=pos; o[:,57+off:61+off]=qa; o[:,61+off:65+off]=qs_; o[:,65+off:69+off]=gs[arm]
            if arm==0: o[:,13:16]=o[:,7:10]-pos
            else: o[:,16:19]=o[:,10:13]-pos
    return np.array(OBS).transpose(1,0,2), np.array(ACT).transpose(1,0,2)
Worig = {n: load_original(n) for n in NAMES}; Wg1 = {n: load(n) for n in NAMES}
def gen_act(o, sv, cv, gov=True, v0=0.154, K=12.0, W=None):
    z=zfun(Worig if W is None else W,o); a=np.clip(z,-1,1); v=o[:,40:47]
    f=cv*v
    if gov: f[:,1]+=lim(v[:,1],v0,K)
    a[:,0:7]=np.clip(sv*z[:,0:7]+f,-1,1); return a
sG1=np.array([.851,.5,.851,.851,.851,.851,.851]); cG1=np.full(7,-1.93)
s4,c4=sc_from_z(1.30,0.94); s6,c6=sc_from_z(1.45,1.11)
sW=sG1.copy(); cW=cG1.copy(); sW[4],cW[4],sW[6],cW[6]=s4,c4,s6,c6
REF2_O, REF2_A = sim_pj(lambda o: policy_act(Worig,o), O0_all, ZTR0, ZR1)
def metrics3(SO, name, REF=None):
    REF = REF2_O if REF is None else REF
    dev0=np.linalg.norm(SO[:,:,54:57]-REF[:,:,54:57],axis=2); dev1=np.linalg.norm(SO[:,:,104:107]-REF[:,:,104:107],axis=2)
    d0=np.linalg.norm(SO[:,:,13:16],axis=2); sp0=np.linalg.norm(SO[:,:,40:47],axis=2)
    dq=np.abs(SO[:,:,19:26]-REF[:,:,19:26]).mean((0,1))
    print('%-22s r0 dev mm @10/20/30/39: %5.1f %5.1f %5.1f %5.1f | r1@39 %5.1f | pk spd %.3f spd30+ %.3f | d0@20/39 %.3f %.3f | dq/j mrad %s'%(
        name,*(dev0[:,[10,20,30,39]].mean(0)*1000),dev1[:,39].mean()*1000,sp0.max(1).mean(),sp0[:,30:].mean(),*d0[:,[20,39]].mean(0), (dq*1000).round(0)))
metrics3(REF2_O, 'REF train orig')
for name, fn in [('orig', lambda o: policy_act(Worig,o)), ('G1 func', lambda o: gen_act(o,sG1,cG1)), ('G1 weights', lambda o: policy_act(Wg1,o)), ('G1 wrist-gains', lambda o: gen_act(o,sW,cW))]:
    SOx,_ = sim_pj(fn, O0_all, ZTG0, ZR1); metrics3(SOx, 'TG '+name)
for name, fn in [('G1 weights', lambda o: policy_act(Wg1,o)), ('G1 wrist-gains', lambda o: gen_act(o,sW,cW))]:
    SOx,_ = sim_pj(fn, O0_all, ZTR0, ZR1); metrics3(SOx, 'TR '+name)
```