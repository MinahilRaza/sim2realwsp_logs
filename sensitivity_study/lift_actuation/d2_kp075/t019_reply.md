HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) destabilises the feedback through joints 0, 2, 4 and 6 (lateral, yaw and wrist corrections; the lateral restoring rate is ~0.78 per step, about twice the delay-stability limit). The resulting ~9-step limit cycle wobbles the approach, triggers the gripper at random heights and opens it during hold.

The lateral analysis closes the argument. The original policy restores lateral errors at 0.78 per step (about 1.3 steps to correct), whereas a loop with 2 steps of delay plus about 1 step of lag is only stable below ~0.45. With rows 0, 2, 4, 6 at 0.4 the rate is 0.32, a time constant of 3 steps, so lag at closing is negligible. The approach remains stable for delay 1-3 and kp 30-50, with p90 ≤ 1.01 where the original was 1.08-1.22. Next I test a small gripper bias as delay compensation. The command slope is ~0.019 per mm of height and the arm moves ~1.7 mm/step, so the 2-step delay is worth ~3.4 mm or ~0.065 of command. I choose 0.1 and check the close/hold statistics for false triggers. I then save and verify the preferred candidate against the original.

```python
def b7(W,d): 
    W={k:v.copy() for k,v in W.items()}; W['b2'][7]+=d; return W
far=(np.linalg.norm(T_[:,7:9],axis=1)>.02)
def holds(Wc,Ob,s):
    X=Ob[Ob[:,:,2]>.84][::10]; g_=policy_forward(Wc,set_vel(X,s))[5][:,7]; return (g_<0).mean(),g_.mean()
for d in (0,.065,.1,.15):
    Wd=b7(Wc1,d); Xs=set_vel(T_,.87); g_=policy_forward(Wd,Xs)[5][:,7]
    out=[]
    for lo,hi in [(-60,-40),(-40,-30),(-30,-20),(-20,-15),(-15,-10),(-10,-5),(-5,0),(0,10)]:
        q=pre&(z*1e3>=lo)&(z*1e3<hi); out.append('%d:%.2f'%(lo,(g_[q]>0).mean()))
    print('bias %.3f  frac>0 by z-bin'%d,' '.join(out),'| far (xy>2cm, z<-30) frac>0 %.3f'%((g_[far&(z*1e3<-30)]>0).mean()),'| n far',(far&(z*1e3<-30)).sum())
    for nm,Ob in [('train',tr['obs']),('target',ta['obs'])]:
        print('    hold',nm,['s%.1f neg %.3f mean %.2f'%(s,*holds(Wd,Ob,s)) for s in (1,.5,.2,0)])
# what fraction of the rewards-relevant target failing states (seed 2,24,25,57,...) would now behave: compare action change magnitude on target failures vs successes, per phase
for nm,m_ in [('train',tr['obs']),('target',ta['obs'])]:
    X=m_.reshape(-1,60); a0=policy_act(Wo,X); a1=policy_act(Wc1,X); print(nm,'mean |action change| per joint',np.abs(a1-a0).mean(0))
```