HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). Robot0 overshoots its handle during the reach, disturbs the pot and fails to grasp, which also disrupts robot1.

No hidden unit is close to constant. Every unit in both layers has a standard deviation of at least 0.45 over all recorded states, and the least influential layer-1 unit still moves the outputs by about half the median unit's amount. Repurposing 14 units to build a pure velocity relay (Fix A) would therefore remove real learned function, so it is a costly fallback. The alternative that uses the network's own computation is Fix B. It scales robot0's joint-velocity input columns by m = α_target/α_train ≈ 1.44, so the network anticipates that momentum carries 44% further per step. It also scales robot0's action rows by s = β_train/β_target ≈ 0.85, so the arm acts with its trained strength. Fix C scales only the action rows. To compare these candidates on many initial states, I'll vectorise the closed-loop reach model. It will run all 100 training initial states (the same distribution the target uses) for 25 steps, and report how far robot0's grip-site path deviates from the original policy's path under training dynamics. First I'll check that the batch model reproduces the single-episode version. Then I'll compute the baseline deviation for the unedited policy under target dynamics; this is the gap any fix should close.

```python
def fk_pos_rot(arm, q):
    Tm=fk(q,fits[arm][4]); Rb=R.from_euler('z',fits[arm][3]).as_matrix()
    pos=np.einsum('ij,nj->ni',Rb,Tm[:,:3,3])+fits[arm][0:3]; Rw=np.einsum('ij,njk->nik',Rb,Tm[:,:3,:3])
    return pos,Rw
def sim_batch(W, O0, zetas, nsteps=25):
    N=O0.shape[0]; o=O0.astype(np.float64).copy()
    Es=[disc(50,zetas[0]),disc(50,zetas[1])]
    q=[o[:,19:26].copy(),o[:,69:76].copy()]; v=[o[:,40:47].copy(),o[:,90:97].copy()]; gs=[o[:,65:69].copy(),o[:,115:119].copy()]
    prev=[o[:,57:61].copy(),o[:,107:111].copy()]
    OBS=[];ACT=[]
    for t in range(nsteps):
        OBS.append(o.copy())
        a=np.asarray(policy_act(W,o)); ACT.append(a)
        o=o.copy()
        for arm in [0,1]:
            off=0 if arm==0 else 50; E=Es[arm]; aa=a[:,0:7] if arm==0 else a[:,8:15]; ga=a[:,7:8] if arm==0 else a[:,15:16]
            g=q[arm]+0.05*aa
            qn=E[0,0]*q[arm]+E[0,1]*v[arm]+E[0,2]*g; vn=E[1,0]*q[arm]+E[1,1]*v[arm]+E[1,2]*g
            acc=50*(g-qn)-2*np.sqrt(50)*zetas[arm]*vn
            q[arm]=qn; v[arm]=vn
            C=fits[('grip','train',arm)]
            gs[arm]=np.concatenate([gs[arm],ga,np.ones((N,1))],1)@C
            pos,Rw=fk_pos_rot(arm,qn)
            qa=R.from_matrix(np.einsum('nij,jk->nik',Rw,fits[(arm,'eef_quat')])).as_quat()
            flip=(qa*prev[arm]).sum(1)<0; qa[flip]*=-1; prev[arm]=qa
            qs=R.from_matrix(np.einsum('nij,jk->nik',Rw,fits[(arm,'eef_quat_site')])).as_quat(); qs[qs[:,3]<0]*=-1
            o[:,19+off:26+off]=qn; o[:,26+off:33+off]=np.cos(qn); o[:,33+off:40+off]=np.sin(qn)
            o[:,40+off:47+off]=vn; o[:,47+off:54+off]=acc; o[:,54+off:57+off]=pos
            o[:,57+off:61+off]=qa; o[:,61+off:65+off]=qs; o[:,65+off:69+off]=gs[arm]
            if arm==0: o[:,13:16]=o[:,7:10]-pos
            else: o[:,16:19]=o[:,10:13]-pos
    return np.array(OBS).transpose(1,0,2), np.array(ACT).transpose(1,0,2)
O0_all=tr['obs'][:,0]
so,sa=sim_batch(W0,tg['obs'][:,0],(0.525,1.05),18)
print('batch vs recorded target r0 err mm', (np.linalg.norm(so[:,:,54:57]-tg['obs'][:,:18,54:57],axis=2).mean(0)*1000).round(1))
REF_O,REF_A=sim_batch(W0,O0_all,(1.05,1.05),25)
TGO,TGA=sim_batch(W0,O0_all,(0.525,1.05),25)
def metrics(SO, name):
    dev0=np.linalg.norm(SO[:,:,54:57]-REF_O[:,:,54:57],axis=2)
    dev1=np.linalg.norm(SO[:,:,104:107]-REF_O[:,:,104:107],axis=2)
    d0=np.linalg.norm(SO[:,:,13:16],axis=2); sp0=np.linalg.norm(SO[:,:,40:47],axis=2)
    print('%-28s r0 dev mm @10/15/20/24: %5.1f %5.1f %5.1f %5.1f | r1 dev @24 %5.1f | r0 peak speed %.3f | r0 dist@15/24 %.3f %.3f'%(
        name, *(dev0[:,[10,15,20,24]].mean(0)*1000), dev1[:,24].mean()*1000, sp0.max(1).mean(), d0[:,15].mean(), d0[:,24].mean()))
metrics(REF_O,'ref (orig, train dyn)')
metrics(TGO,'orig, target dyn')
```