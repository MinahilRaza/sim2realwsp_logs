HYPOTHESIS: The target handle has a return spring (with stiction) that the training handle lacks, so the lever no longer props the fingers open during turning and pulling. The policy's own gripper loop closes them: to a median width of 0.036 m while turning and 0.004 m while pulling. Its finger-width-gated turning and pulling drives then collapse.

The pull phase in training also relies on the lever propping a finger open (asymmetry in 95% of pull steps, width 0.04 m). In target pull states the fingers are fully closed and the pull drive is only 0.35, against 1.54 in training. Opening the fingers restores 1.30. In training states, opening the fingers only mildly strengthens both drives (+0.25), so gating the gripper open during turn and pull is consistent with what the policy experienced in training.

Next I will build an offline closed-loop evaluation for each candidate edit:
1. Find each recorded state's finger set point under the edited policy.
2. Evaluate the arm actions at that finger position.
3. Report the turn, pull and hold drives per phase in both environments.

The candidates are A, a gripper gate via unit 248 or 2, and B, a fundamentally different arm-feedforward gate that adds the turning push directly through the same phase unit without touching the gripper. For B I will also check the open (door-held) phase, where the drive must stay positive in the pull direction so the door is not pushed shut.

```python
v_def = (Atr_[:,:7].mean(0) - Atg_[:,:7].mean(0)); print('deficit vector train-target turning', v_def.round(2))
def arm_edit(j, kappa, v=v_def):
    W=Wcopy(); c=H1['approach'][:,j].mean(); dh=H1['turn'][:,j].mean()-c
    W['W2'][:7,j] += kappa*v/dh; W['b2'][:7] -= kappa*v/dh*c; return W
def closed_loop_eval(Wd, X, n=800, seed=4):
    Xs=X[np.random.default_rng(seed).choice(len(X),min(n,len(X)),replace=False)]
    out=policy_forward(Wd,Xs)[5]
    # set point scan
    cm=[];arm=[]
    for f in fgrid:
        Y=Xs.copy(); Y[:,gq.start]=f; Y[:,gq.start+1]=-f; Y[:,S('gripper_qvel')]=0
        o_=policy_forward(Wd,Y)[5]; cm.append(o_[:,7]); arm.append(np.clip(o_[:,:7],-1,1))
    cm=np.array(cm); arm=np.array(arm)
    j=np.array([ (np.where(cm[:,i]>0)[0][0] if (cm[:,i]>0).any() else len(fgrid)-1) for i in range(len(Xs))])
    A=arm[j,np.arange(len(Xs))]
    return np.median(fgrid[j]), (A@u).mean(), (A@u_pull).mean()
evsets={'tr_appr':otr[lab_tr=='approach'],'tr_eng':otr[lab_tr=='engage'],'tr_turn':Xtr,'tr_pull':otr[lab_tr=='pull'],'tr_open':otr[lab_tr=='open'],
        'tg_eng':otg[lab_tg=='engage'],'tg_turn':Xtg,'tg_pull':otg[lab_tg=='pull'],'tg_open':otg[lab_tg=='open']}
cands={'orig':W0,'A248_0.6':gate_edit(248,0.6),'A2_0.6':gate_edit(2,0.6),'B2_k0.5':arm_edit(2,0.5),'B2_k1.0':arm_edit(2,1.0)}
for nm,Wd in cands.items():
    r={k:tuple(np.round(closed_loop_eval(Wd,X),3)) for k,X in evsets.items()}
    print(nm, r)
```