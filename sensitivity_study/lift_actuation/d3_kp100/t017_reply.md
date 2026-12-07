HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the high-gain feedback directions of the policy into a 10-16 step limit cycle that disturbs the grasp and swings the gripper command open.

The off-path check supports the candidate. Kc=10 with joint 1 at 0.6 is unstable in 0% of states at d=3 in every set (target reach, grasp, hold, train transitions, calm reach, calm hold), and in at most 1% at d=4. The original is unstable in 78-100%. Kc=13 fails 36% of the calm hold states, and uniform 0.25 has 25% unstable there at d=4. Two parts remain: the lead alternative on these tightest sets, for a fair comparison, and the gripper's own loop. The gripper command depends on finger position and velocity, and with a delay that could flutter. I will vary width and closing speed at calm states near the grasp and in hold, and check whether closing reinforces the close command.

```python
def gw(ob,width,vel): 
    o=ob.copy(); o[:,56]=width/2; o[:,57]=-width/2; o[:,58]=-vel/2; o[:,59]=vel/2; return o
pre=np.concatenate([calm(e,tA[e]-8,.6,4,False) for e in succ]); near=np.concatenate([calm(e,tA[e]-4,.6,4,False) for e in succ])
far=np.concatenate([calm(e,60,.6,4,False) for e in succ]); hold=np.concatenate([calm(e,250,1.,4,True) for e in succ])
for nm,ob in [('far t60',far),('pre (-8)',pre),('near(-4)',near)]:
    print(nm,'out7 mean/frac>0 by width (vel 0, then closing 0.1 m/s total)',[(wd,round(float((x7:=fwd(Wo,gw(ob,wd,0.))[:,7]).mean()),2),round(float((x7>0).mean()),2)) for wd in (.08,.07,.06,.05,.04)],[(wd,round(float((x8:=fwd(Wo,gw(ob,wd,.1))[:,7]).mean()),2)) for wd in (.075,.065,.055)])
    print('    arm out (joints 1,3,5) at width .08 vs .05:',fwd(Wo,gw(ob,.08,0))[:,[1,3,5]].mean(0).round(2),fwd(Wo,gw(ob,.05,0))[:,[1,3,5]].mean(0).round(2))
print('hold out7 by width',[(wd,round(float((x9:=fwd(Wo,gw(hold,wd,0.))[:,7]).mean()),2),round(float((x9<0).mean()),2)) for wd in (.06,.05,.04,.03,.02)])
# hold: opening velocity kick
print('hold out7 at actual width, finger vel opening .05, closing .05:',fwd(Wo,gw(hold,.042,-.05))[:,7].mean().round(2),fwd(Wo,gw(hold,.042,.05))[:,7].mean().round(2))
# lead alternative on the tightest sets
def radii_l(ob,held,M,tau,d):
    Kq,Kv,Ka=gains(Wo,ob,held); o_=policy_forward(Wo,ob)[5]; r=[]
    for i in range(len(ob)):
        P=M.copy(); P[np.abs(M@o_[i,:7])>1]=0
        ev=np.linalg.eigvals(loopmat(P@Kq[i,:7],P@(Kv[i,:7]+tau*Kq[i,:7]),P@Ka[i,:7],d)); per=np.where(np.abs(np.angle(ev))>1e-3,2*np.pi/np.maximum(np.abs(np.angle(ev)),1e-9),1e9)
        m=per<60; r.append(np.abs(ev[m]).max() if m.any() else 0.)
    return np.array(r)
for tau,M,nm in [(0,np.diag(Sv(10,.6)),'pj10'),(.05,np.diag(Sv(10,.6)),'pj10+lead.05'),(.15,np.diag(Sv(10,.6)),'pj10+lead.15'),(.15,np.eye(7),'lead.15 only')]:
    for s in ('train calm hold','tgt held','train grasp/lift'): 
        r=radii_l(sets[s][0],sets[s][1],M,tau,3); r4=radii_l(sets[s][0],sets[s][1],M,tau,4); print('%-14s %-18s d3 med %.3f p95 %.3f unst %.3f | d4 unst %.3f'%(nm,s,np.median(r),np.percentile(r,95),(r>1.005).mean(),(r4>1.005).mean()))
```