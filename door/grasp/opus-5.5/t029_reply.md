HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s). The policy sets its approach push from finger 2's position. When the weak door-side finger 1 is blocked, it reads "open" and pins finger 1 against the lever; a fix should make the approach read the less-open finger without disturbing turning and pulling.

The network does read finger 1 in layer 0 (column norm 1.56 versus 1.98 for finger 2), but downstream that signal barely moves the push. There are no dead or constant units to spare, so a hand-built detector unit would have to overwrite a working one. Before falling back to unit selection or a gated override, I want to know whether the simple global substitution (finger-2 input read as a mix of both fingers) actually harms what matters later. That means the arm's effort along the direction the handle moves during turning and pulling, and the gripper's average command (grip retention), not raw action differences. I'll fit separate phase-local Jacobians (data models) for the turn and pull/hold phases and estimate each phase's task direction from the handle's recorded motion. Then I'll compare original versus α = 0.5 and α = 1 on these task-relevant quantities in both environments. Changes of a few percent with an unchanged average a7 sign would make the global substitution acceptable; large drops would rule it out.

```python
def fitJ(Ob, mask_fn):
    dqs=[];des=[]
    for e in range(Ob.shape[0]):
        for t in range(Ob.shape[1]-1):
            if mask_fn(e,t):
                dqs.append(Ob[e,t+1,jp]-Ob[e,t,jp]); des.append(Ob[e,t+1,ep_]-Ob[e,t,ep_])
    dqs=np.array(dqs); des=np.array(des); J,_,_,_=np.linalg.lstsq(dqs,des,rcond=None)
    pr=dqs@J; return J, [round(1-((des[:,k]-pr[:,k])**2).mean()/des[:,k].var(),3) for k in range(3)]
J_turn, r2t = fitJ(O[:40], lambda e,t: ph_tr[e,t]==1)
J_pull, r2p = fitJ(O[:40], lambda e,t: ph_tr[e,t] in (2,3) and t<300)
print('R2 turn', r2t, ' pull', r2p)
hp=OBS_FIELDS['handle_pos']
def task_dir(Ob, ph, k):
    v=[]
    for e in range(Ob.shape[0]):
        for t in range(Ob.shape[1]-1):
            if ph[e,t]==k: v.append(Ob[e,t+1,hp]-Ob[e,t,hp])
    v=np.array(v).sum(0); return v/np.linalg.norm(v)
u_turn=task_dir(O[:100],ph_tr,1); u_pull=task_dir(O[:100],ph_tr,2)
print('turn dir', u_turn.round(2), ' pull dir', u_pull.round(2))
def phase_metrics(Ob, ph, Wd, alpha=0.0):
    X=Ob.reshape(-1,64); p=ph.reshape(-1)
    Xa = obs_alpha(X,alpha) if alpha>0 else X
    a=act(Xa,Wd)
    out={}
    for k,n,J,u in [(1,'turn',J_turn,u_turn),(2,'pull',J_pull,u_pull),(3,'hold',J_pull,u_pull)]:
        m=p==k; e=(0.05*a[m,:7])@J
        out[n]=(round((e@u).mean()*1000,2), round(a[m,7].mean(),3), round((a[m,7]>0).mean(),3))
    return out
for al in [0.0,0.5,1.0]:
    print('alpha',al,'train', phase_metrics(O,ph_tr,Wor,al))
    print('alpha',al,'target', phase_metrics(Ot,ph_tg,Wor,al))
```