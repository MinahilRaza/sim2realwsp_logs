HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the high-gain feedback directions of the policy into a 10-16 step limit cycle that disturbs the grasp and swings the gripper command open.

Singular-direction detuning gives the best trade-off. M13·K has well-spread eigenvalues (about −5 to −16), and the d=3 oscillatory radius is about 0.92-0.95 in all phases, with no state above 1.005. Msv10 also has 0 unstable states at d=4 and d=5 and only 4% at 1.3x gain. Both keep 63-88% of the slow approach speed, compared with 25% for uniform 0.25. Before saving I need to check three things that the linear analysis ignores. First is the saturation of joint 1 during descent, since mixing uses pre-clip values. Second is how far the slow manifold moves in eef space under the new output map. Third is whether the gripper command stays correct once the dither is gone, using dither-averaged recorded states. Shifts of a few millimetres and correct gripper signs would support saving.

```python
for Kc in (13,10): print('M%d\n'%Kc,Msv(Kc).round(2))
def newout(W,M,o): 
    out=policy_forward(W,o)[5]; out=out.copy(); out[:,:7]=out[:,:7]@M.T; return out
# 1. eff. actions on recorded training obs, dither-averaged over 6 steps, by phase
def phase_act(M):
    for k,(t,h) in phases.items():
        ob=T['obs'][succ][:,t-3:t+3].reshape(-1,60)
        o0=np.clip(newout(Wo,np.eye(7),ob),-1,1).mean(0); o1=np.clip(newout(Wo,M,ob),-1,1).mean(0)
        print('  %-8s'%k,'orig',o0.round(2),'new',o1.round(2))
for nm in (10,): print('Msv',nm); phase_act(Msv(nm))
print('uniform .25'); phase_act(.25*np.eye(7))
# 2. manifold shift: linear solve for dq s.t. new clipped action on smoothed states equals old action mean (unsaturated rows)
def shift(M,k,speed=.9):
    t,h=phases[k]; R_=[]
    for e in succ:
        o6=T['obs'][e,t-3:t+3]; q=o6[:,JP].mean(0)[None]; v=o6[:,JV].mean(0)[None]; base=o6[2:3]; ac=np.zeros((1,7))
        ob=rebuild(base,q,v,ac,h); out=newout(Wo,np.eye(7),ob)[0,:7]
        a_ff=np.clip(v[0]/.161*speed,-1,1); Kq,_,_=gains(Wo,ob,h); MK=M@Kq[0][:7]; mo=M@out
        un=np.abs(mo)<1.0
        dq=np.linalg.lstsq(MK[un],(a_ff-mo)[un],rcond=0.05)[0]; p0,_=fk(q);p1,_=fk(q+dq); R_.append(np.r_[(p1-p0)[0]*1000,np.linalg.norm(dq)])
    return np.array(R_)
for nm,M in [('orig',np.eye(7)),('Msv13',Msv(13)),('Msv10',Msv(10)),('uniform.25',.25*np.eye(7)),('perjoint13',np.diag(S_pj))]:
    print(nm,{k:shift(M,k).mean(0).round(2).tolist() for k in ['reach45','near70','desc82','hold300']})
# 3. gripper command on dither-averaged (6-step) states, training
for k,(t,h) in {**phases,'lift110':(110,True),'grasp96':(96,False)}.items():
    g=[fwd(Wo,rebuild(T['obs'][e,t:t+1],T['obs'][e,t-3:t+3,JP].mean(0)[None],T['obs'][e,t-3:t+3,JV].mean(0)[None],np.zeros((1,7)),h))[0,7] for e in succ]; 
    print(k,'gripper out (calm) mean %.2f min %.2f max %.2f'%(np.mean(g),np.min(g),np.max(g)))
```