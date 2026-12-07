HYPOTHESIS: A constant 3-step action delay plus a 1.5 times stiffer arm controller (kp about 75) makes the policy's very high feedback gain (|da/dq| about 100 per rad, near bang-bang) unstable, and the small chatter seen in training becomes a large limit cycle.

The eigenvalue table is informative. The policy's joint gain is so high (largest eigenvalue about -80 to -115 per rad, where one step of full action moves a joint 0.01 rad) that even the training loop is locally unstable (radius about 1.4) and lives on a one-step chatter bounded by the clip. That chatter is small without delay. With a 3-step delay the unstable mode is slow and the limit-cycle amplitude grows with delay times maximum speed, which is what the data show. A stable 3-step-delay loop needs an integrator gain of about 0.1-0.2 per step, so a joint gain of about 10-20 per rad, far below 100. Next I look at which joint-space directions carry the high gain, how they compare with the velocity gain (an existing lead term), how consistent they are over phases, and how far the pre-clip outputs exceed the clip. A few consistent directions would allow a targeted output-side gain reduction that leaves the slow approach motion intact.

```python
def avgK(Wt,d,ph,n=80,seed=1):
    G=[]
    for o,g,_ in states(d,ph,n,seed):
        G.append(gains(Wt,o,g,False))
    return [np.array([x[i] for x in G]) for i in range(3)]
KS={}
for ph in ('approach','near','lifted'):
    Ks,Kvs,Kas=avgK(W,tr,ph); KS[ph]=(Ks,Kvs,Kas)
    Km=Ks.mean(0); Kvm=Kvs.mean(0); Kam=Kas.mean(0)
    U,Sg,Vt=np.linalg.svd(Km); lam=np.linalg.eigvals(Km)
    print(ph,'mean K eig',np.round(np.sort(lam.real),1),' sv',np.round(Sg,1))
    print('   per-state eig (sorted) median',np.round(np.median([np.sort(np.linalg.eigvals(k).real) for k in Ks],0),1))
    print('   rel. variation ||K-Km||/||Km||',np.median([np.linalg.norm(k-Km) for k in Ks])/np.linalg.norm(Km))
    print('   Kv eig',np.round(np.sort(np.linalg.eigvals(Kvm).real),2),' Ka eig',np.round(np.sort(np.linalg.eigvals(Kam).real),3))
    # relation of Kv to K along top-singular inputs
    for i in range(3): 
        print('   v%d'%i,Vt[i],'u',U[:,i],'sv',Sg[i],' u^T Kv v',U[:,i]@Kvm@Vt[i],' lead ratio',U[:,i]@Kvm@Vt[i]/Sg[i],' u^T Ka v',U[:,i]@Kam@Vt[i])
    print('   diag K',np.diag(Km)); print('   diag Kv',np.diag(Kvm)); 
# pre-clip outputs magnitudes by phase
for n,d in (('train',tr),('target',te)):
    for t0,t1 in ((0,20),(20,60),(60,100),(100,150),(150,500)):
        y=pre_out(W,d['obs'][:,t0:t1].reshape(-1,60).astype(float))
        print(n,t0,t1,'|pre| mean',np.abs(y).mean(0).round(2),'mean',y.mean(0).round(2),'frac sat',(np.abs(y)>1).mean(0).round(2))
# chatter period in train lifted
a=tr['actions'][:,300:500]; print('train sign flips per step (lifted window)', (np.diff(np.sign(a),axis=1)!=0).mean((0,1)))
a=te['actions'][:,300:500]; print('target sign flips', (np.diff(np.sign(a),axis=1)!=0).mean((0,1)))
# fields: contribution to K by obs block (lifted)
S_=states(tr,'near',40); 
for nm,sl in F.items():
    if nm in('joint_vel','joint_acc','gripper_qpos','gripper_qvel'): continue
    r=[]
    for o,g,_ in S_:
        M=obs_tangent(o,g); M2=np.zeros_like(M); M2[sl]=M[sl]; r.append(jac_dirs(W,o,M2,1e-3)[:7])
    Kf=np.mean(r,0); print('near contribution',nm,'norm',np.linalg.norm(Kf,2).round(1),'eig',np.round(np.sort(np.linalg.eigvals(Kf).real),1),'sym diag',np.diag(Kf).round(1))
```