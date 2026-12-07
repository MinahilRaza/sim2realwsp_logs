HYPOTHESIS: A 3-step action delay plus a 1.22 times stronger arm response turn the policy's high-gain feedback into a limit cycle. The gripper integrates sign(a7) at 0.2 per step, so a run of about 5 negative a7 signs takes a fully closed command (+1) to 0 (opening about 0.04, the cube width) and the grip force vanishes. Training chatter alternates every step or two and never gets that far, the delayed loop's chatter has longer runs.

Run 17 settles the gripper question. With the cube away from the fingers, the integrated sign(a7) model at speed 0.2 gives R2 0.990 (training) and 0.993 (target, lag 3). A proportional a7 gives 0.915 and 0.877, and sign(a7) alone gives 0.961 and 0.949. The closing side in training is thin (12 states in the 0.1 to 0.5 bin, 1 above), so its 0.004 to 0.005 per step rests mainly on the target. The loss table also splits into two kinds. In seeds 36 and 40 most losses have applied a7 of 0.6 to 0.7 and a gap that never opens afterwards, so they look like z dipping under 0.84 with the cube still held, a height problem and not a grip problem. In the other seeds the applied a7 is mostly near 0 or negative beforehand and the gap widens later. My earlier "a7 turns negative and the cube is lost" therefore covers only part of the cases. I also wrote that the 20 target episodes show 10 clean failures, and the table shows re-grasps inside the successes as well.

This run tests the mechanism and does not choose an edit. I will reconstruct the integrated command c(t) from the recorded actions with lag 3, and compare how long its negative runs are in training and target while the cube is grasped. Then I check, with forward passes on recorded states, whether attenuating the joint_vel and joint_acc input columns (the delay argument says their value after 3 steps is about 0.06 of what is read) shortens those runs. I will look at one strength, 0.06, for vel only, acc only and both, on both environments, so that 0.06 comes from the plant and not from a search. I should also see whether the approach and closing phases change, because that is the risk of the edit. The predicted outcome under my hypothesis is that target grasped runs of 4 or more negative signs are common and training ones are rare. If they are equally common in training, the grip-run mechanism is wrong.

```python
def held(o): 
    gap=o[:,56]-o[:,57]; return (gap>0.034)&(gap<0.05)&(np.linalg.norm(o[:,7:10],axis=1)<0.035)&(o[:,2]>0.825)
def runs(neg,mask):
    L=[];c=0
    for n,m in zip(neg,mask):
        if m and n: c+=1
        else:
            if c: L.append(c)
            c=0
    if c: L.append(c)
    return np.array(L)
def cmd(a7,kk,sp=0.2):
    c=0.0;out=[]
    for x in np.concatenate([np.zeros(kk),a7[:len(a7)-kk]]): c=float(np.clip(c+sp*np.sign(x),-1,1)); out.append(c)
    return np.array(out)
def summarize(nm,d,eps,kk,A7=None):
    rl=[];cm=[];mn=[];n=0;neg=0;tot=0
    for e in eps:
        o=d['obs'][e]; m=held(o); a7=d['actions'][e][:,7] if A7 is None else A7[e]
        c=cmd(a7,kk); r=runs(a7<0,m); rl.append(r); cm.append(c[m]); tot+=m.sum(); neg+=(a7[m]<0).sum()
        mn.append((c[m]<0.2).mean() if m.sum() else np.nan)
    R_=np.concatenate(rl); C_=np.concatenate(cm)
    print(nm,'held steps',int(tot),'frac a7<0',round(neg/max(tot,1),3),'neg runs: n',len(R_),'per 100 held steps',round(100*len(R_)/max(tot,1),2),'P(run>=4)',round(float((R_>=4).mean()),3),'max',int(R_.max()) if len(R_) else 0,'| cmd c: mean',round(float(C_.mean()),2),'frac c<0.2',round(float((C_<0.2).mean()),3))
print('RECORDED ACTIONS'); summarize('train all100',tr,range(100),0); summarize('train matched 20',tr,idx,0); summarize('target all',tg,range(20),3)
summarize('target succ',tg,[e for e in range(20) if tg['success'][e]],3); summarize('target fail',tg,fails,3)
# counterfactual: attenuate velocity / acceleration columns of W0 by 0.06 (no arm scaling), forward passes on recorded obs
def colW(fv,fa):
    W=dict(P); W0=P['W0'].copy(); W0[:,31:38]*=fv; W0[:,38:45]*=fa; W['W0']=W0; return W
def a7_cf(W,d): return np.array([policy_act(W,d['obs'][e])[:,7] for e in range(len(d['obs']))])
print('COUNTERFACTUAL (forward passes on recorded obs, f=0.06 from plant)')
for lab,fv,fa in (('none',1,1),('vel',0.06,1),('acc',1,0.06),('both',0.06,0.06)):
    W=colW(fv,fa)
    summarize('target '+lab,tg,range(20),3,A7=a7_cf(W,tg)); summarize('train '+lab,tr,range(100),0,A7=a7_cf(W,tr))
    # approach/closing on training: agreement of a7 sign with original, by phase (distance to cube)
    o=tr['obs'].reshape(-1,60); dd=np.linalg.norm(o[:,7:10],axis=1); b=policy_act(P,o); q=policy_act(W,o)
    for nm,m in (('far >0.1',dd>0.1),('mid 0.04-0.1',(dd>0.04)&(dd<=0.1)),('near <0.04',dd<=0.04)):
        print('   ',lab,nm,'n',int(m.sum()),'a7 sign change',round(float((np.sign(b[m,7])!=np.sign(q[m,7])).mean()),3),'arm mean|da|',round(float(np.abs(b[m,:7]-q[m,:7]).mean()),3))
```