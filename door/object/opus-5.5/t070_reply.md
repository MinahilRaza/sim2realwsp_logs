HYPOTHESIS: The target handle has a return spring (with stiction) that the training handle lacks, so the lever no longer props the fingers open during turning and pulling. The policy's gripper loop closes them, and its finger-width-gated turning and pulling drives collapse.

Both candidate families raise the target drive in the closed-loop evaluation, with approach and engagement nearly unchanged:
- **Gripper gate A** (unit 248, δ 0.6): target turn 0.28 → 0.91, target pull 0.37 → 1.25. Training approach is unchanged (-1.30).
- **Arm-feedforward B** (κ 1.0): target turn → 1.20, target pull → 1.13. It also inflates training-phase drives more (open-phase turn push 0.53 → 1.15) and changes training engagement more (0.755 → 0.666).

A projection onto one direction does not show whether the joint pattern is right. Fix A keeps the policy's own state-dependent action, while B adds a fixed vector. So I will compare full action vectors in target turning and pull states against the nearest matched training actions: cosine similarity and mean absolute error, for original, A and B. I will also check how the gate units (248 and 2) switch on as a function of handle angle, to confirm the gate is already active early in the turn, where the target first diverges.

```python
# NN training reference for target pull states as well
mp_tr = lab_tr=='pull'; Xtrp=otr[mp_tr]; Atrp=atr[mp_tr]; Xtgp=otg[lab_tg=='pull']
nnp = NearestNeighbors(n_neighbors=1).fit(key(Xtrp)); _,iip=nnp.kneighbors(key(Xtgp)); iip=iip[:,0]
def cl_actions(Wd, X):
    cm=[];arm=[]
    for f in fgrid:
        Y=X.copy(); Y[:,gq.start]=f; Y[:,gq.start+1]=-f; Y[:,S('gripper_qvel')]=0
        o_=policy_forward(Wd,Y)[5]; cm.append(o_[:,7]); arm.append(np.clip(o_[:,:7],-1,1))
    cm=np.array(cm); arm=np.array(arm)
    j=np.array([(np.where(cm[:,i]>0)[0][0] if (cm[:,i]>0).any() else len(fgrid)-1) for i in range(len(X))])
    return arm[j,np.arange(len(X))]
def cos(a,b): return (np.sum(a*b,1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-9))
sel=np.random.default_rng(5).choice(len(Xtg),800,replace=False); selp=np.arange(len(Xtgp))
for nm,Wd in [('orig',W0),('A248_0.6',cands['A248_0.6']),('A2_0.6',cands['A2_0.6']),('B2_k1.0',cands['B2_k1.0'])]:
    At=cl_actions(Wd,Xtg[sel]); Ap=cl_actions(Wd,Xtgp)
    print(f'{nm:9s} turn: cos to train-NN {cos(At,Atr_[ii[sel],:7]).mean():.3f} |diff| {np.abs(At-Atr_[ii[sel],:7]).mean():.3f} | pull: cos {cos(Ap,Atrp[iip,:7]).mean():.3f} |diff| {np.abs(Ap-Atrp[iip,:7]).mean():.3f}')
_,_,_,_,h1t,_=policy_forward(W0, otg.reshape(-1,64)); h1t=h1t.reshape(20,500,256)
H=otg[:,:,hq][...,0]; Lt=lab_tg
for lo,hi in [(-0.01,0.01),(0.01,0.05),(0.05,0.1),(0.1,0.2),(0.2,0.5),(0.5,1.0),(1.0,1.6)]:
    s=(H>=lo)&(H<hi)&(otg[:,:,hg][...,0]<0.05)&(np.linalg.norm(otg[:,:,S('handle_to_eef_pos')],axis=-1)<0.07)
    print(f'target near handle hq[{lo},{hi}) n={s.sum():5d} h1[248] {h1t[s][:,248].mean():+.2f}  h1[2] {h1t[s][:,2].mean():+.2f}')
```