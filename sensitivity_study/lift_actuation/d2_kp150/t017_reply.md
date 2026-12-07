HYPOTHESIS: The 2-step action delay plus the 1.2-1.4x stronger arm response turn the policy's high-gain arm feedback into a limit cycle of about 7 steps. Dead-time compensation with constants from the late phase should stabilise all phases, including the hold where drops happen.

Averaging was the main reason the hold phase stayed marginal. With late-phase S and late Jacobian the training hold states go from 34% above 1 (median 0.987) to 4% (0.947), lift from 27% to 6% and grasp from 7% to 2%. The target-recorded hold goes from 8% to 0%. The t+2 action error barely moves (reach 0.144 to 0.145, grasp 0.149 to 0.158, late 0.109 to 0.111). The residual mode has a period of 11 steps spread over all joints, so it is a slow loop and not the 7-step one.

Removing the lead or the pending term from the saved edit gives 76% and 88% unstable hold states, so both are needed. alpha_v=0 is better than the saved edit in hold (14%), but worse than the late constants. With the three late-phase ablations and two late variants, the tally is now 18 weight sets scored offline. The late set is the one the physics asks for (compensation computed where it must hold), but I noticed the problem after seeing scores.

One thing is still wrong in the reach. Column 1 of S feeds joint 1's clipped excess (raw about 2.4) into joint 3, about +0.48, and the reach path is over-driven there (a3 0.92 against 0.69). Where joint 1 is clipped, its raw output no longer represents its velocity, so decoupling through that column has no physical basis. I build one variant with only the off-diagonal entries of column 1 zeroed.

I'll accept it if joint-3 reach error falls clearly below 0.23 and the hold fraction stays at or below about 5%, and otherwise keep the late-S, late-D set unchanged. I also run both at delay 1 and 3 and at arm gains of 0.8, 1.0 and 1.2 times the target, per phase, so the robustness statement is measured and not just the nominal point.

```python
def build4(drop1=False,jk=None):
    N=build3(KvL,KqL,Jk_late)
    if drop1:
        Sm=rho*np.linalg.inv(np.eye(7)-(1-av_p)*KvL*G_tr-rho*KqL*pend); d=Sm[1,1]; Sm[:,1]=0; Sm[1,1]=d
        N['W2'][:7]=Sm@W['W2'][:7]; N['b2'][:7]=Sm@W['b2'][:7]
    return N
A=build4(False); B=build4(True)
def reach_err(N):
    a=np.clip(policy_forward(N,tro.reshape(-1,60))[5].reshape(100,500,8),-1,1); r=np.clip(rho*refT[:,2:75,:7],-1,1)
    return np.round(np.sqrt(((a[:,2:75,:7]-r)**2).mean((0,1))),2), round(float(a[:,2:75,3].mean()),2), err(N)
for tag,N in (('A late S, late D',A),('B same, col-1 offdiag 0',B)):
    allphase(tag,N); pj,a3,e3=reach_err(N); print('   reach per joint err',pj,'mean a3 reach',a3,'(rho*intended 0.69) | t+2 err reach/grasp/late',e3)
def plant_scaled(s):
    phi,beta,c,e=P_tg[:4]; return (phi,beta*s,c,e*s)
def grid(tag,N):
    global W,Jk
    for nm,P,d in (('delay1',P_tg,1),('delay2',P_tg,2),('delay3',P_tg,3),('gain0.8',plant_scaled(.8),2),('gain1.2',plant_scaled(1.2),2)):
        W=N; o=[]
        for p in ('reach','grasp','lift','hold'):
            Jk=Jk_reach if p=='reach' else Jk_late; r=np.concatenate([[spec(s,P,d)[0] for s in TS[(n,p)]] for n in ('train','target')]); o.append('%s %.3f/%.2f'%(p,np.median(r),(r>1).mean()))
        W=Wsave; Jk=Jk_reach; print('  %-22s %-8s'%(tag,nm),' | '.join(o))
grid('A',A); grid('B',B); grid('saved (avg)',sv)
# gripper row under the final candidates (a7 unaffected by S, but sees W0 changes): onset on train observations vs original, held-phase open fraction
for tag,N in (('A',A),('B',B)):
    a7=np.clip(policy_forward(N,tro.reshape(-1,60))[5].reshape(100,500,8)[...,7],-1,1); on=onset(tro,a7,0); H=tro[:,150:480,2]>0.845; print(tag,'close-onset step/|g2c|/z/xy mean',np.nanmean(on,0).round(4),'(orig',np.nanmean(on_tr,0).round(4),') held frac a7<0 %.2f (orig %.2f)'%((a7[:,150:480][H]<0).mean(),(tr['actions'][:,150:480,7][H]<0).mean()))
open('/work/notes.md','a').write('\n- Run 16: late-phase S+D: train hold frac>1 0.34->0.04, t+2 errors ~unchanged. Run 17: column-1 off-diag variant B vs A (late S, late D), plus delay/gain variation. 18 weight sets scored so far.\n')
```