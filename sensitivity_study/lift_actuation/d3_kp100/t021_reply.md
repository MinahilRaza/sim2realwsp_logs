HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the high-gain feedback directions of the policy into a 10-16 step limit cycle that disturbs the grasp and swings the gripper command open.

The explanation holds. At the same time steps, calm hold has Kq 1.5-1.7 times higher than the dithered hold (joint 4: 69 against 43, joint 6: 101 against 69). The rule was therefore fed gains that are too low for the state the arm will settle in. The weakest mode has a period of about 20 steps and is spread over all joints, so no single joint is to blame. I declare two variants now and will not save anything in this block. v2a uses the same rule and the same Kc=10 with the calm-hold gains on joints 0, 2, 4, 5, 6, and keeps joints 1 and 3 at 0.65 and 0.55. v2b does the same but lowers joints 1 and 3 to 0.5 and 0.4. The decision order is fixed: take v2a if it has zero unstable states at 1.0x and 1.3x in all seven sets, else v2b under the same test, else report that neither passes. The descent must also still carry the hand deeper than the per-episode reopening margin, and I will check the selected one on episodes and times I have not used.

```python
Khold=np.abs(np.diagonal(Kcalm['calm hold'][0][:,:7],axis1=1,axis2=2)).mean(0)
Sa=np.minimum(1,10/Khold); Sa[1]=.65; Sa[3]=.55; Sb=Sa.copy(); Sb[1]=.5; Sb[3]=.4
def rad_g(ob,h_,M,d,g):
    Kq,Kv,Ka=gains(Wo,ob,h_); o_=policy_forward(Wo,ob)[5]; r=[]
    for i in range(len(ob)):
        P=g*M; P=P.copy(); P[np.abs(M@o_[i,:7])>1]=0; ev=np.linalg.eigvals(loopmat(P@Kq[i,:7],P@Kv[i,:7],P@Ka[i,:7],d)); per=np.where(np.abs(np.angle(ev))>1e-3,2*np.pi/np.maximum(np.abs(np.angle(ev)),1e-9),1e9); m=per<60
        r.append(np.abs(ev[m]).max() if m.any() else 0.)
    return np.array(r)
res={}
for nm,S_ in [('v1',S),('v2a',Sa),('v2b',Sb)]:
    M_=np.diag(S_); ok_=True; print(nm,S_.round(3),'slow',[round(float(slowM(k,M_)),2) for k in ['reach45','near70','desc82']])
    for s,(ob,h_) in sets.items():
        a=(rad_g(ob,h_,M_,3,1.)>1.005).mean(); b=(rad_g(ob,h_,M_,3,1.3)>1.005).mean(); c=(rad_g(ob,h_,M_,4,1.)>1.005).mean(); d0=(rad_g(ob,h_,M_,0,1.)>1.005).mean(); ok_&=(a==0)&(b==0)
        print('   %-20s unstable d3 %.3f | 1.3x %.3f | d4 %.3f | d0 %.3f'%(s,a,b,c,d0))
    print('   PASS' if ok_ else '   FAIL','shift mm',{k:shift(M_,k,speed=.6).mean(0)[:3].round(1).tolist() for k in ['near70','desc82']}); res[nm]=ok_
# per-episode grasp-depth requirement: descent needed between open-hand close onset and closed-still positive crossing
zo=zcross(.08,0.,.6); zc_=zcross(.045,0.,.6); need=1000*(zc_-zo); print('descent needed while closing (mm): mean %.1f p90 %.1f max %.1f'%(need.mean(),np.percentile(need,90),need.max()))
for u_ in (.61,.45,.35): print('  available at slow ratio %.2f: %.1f mm; episodes with need above it: %d of %d'%(u_,u_*2.18*9,(need>u_*2.18*9).sum(),len(need)))
```