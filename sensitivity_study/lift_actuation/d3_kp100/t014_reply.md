HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the high-gain feedback directions of the policy into a 10-16 step limit cycle that disturbs the grasp and swings the gripper command open.

Per-joint detuning at Kc=13 moves the approach path least (2 mm), and its d=3 radius is 0.91-0.97. Its weak spot is a slow (T about 48) hold mode near 0.99, which comes from joint 1 staying at full gain while its partner joint 3 is cut to 0.61. Joints 1 and 3 drive the descent and lift together, so scaling joint 1 by about the same factor as joint 3 keeps their ratio. A matching point concerns the grasp: in training the fingers travel about 6 steps between the close command and contact, and in the target about 9. An approach slowed to about 0.67 would therefore reproduce the trained grasp depth. I will test joint-1-matched variants, and check on dither-averaged approach states with v scaled by 0.67 where the gripper command crosses zero. A crossing near the training zoff would confirm that the slower approach is safe.

```python
def Sv(Kc,j1): s=np.minimum(1,Kc/Kd); s[1]=j1; return s
cands={'pj13':Sv(13,1.),'pj13 j1=.6':Sv(13,.61),'pj10 j1=.47':Sv(10,.47),'pj10 j1=.6':Sv(10,.6),'uniform.25':np.full(7,.25),'uniform.33':np.full(7,.33)}
for nm,S in cands.items():
    tab2(nm,np.diag(S)); print('     S',S.round(2),'shift',{k:shift(np.diag(S),k,speed=sp).mean(0)[:3].round(1).tolist() for k,sp in [('near70',.67),('desc82',.67),('hold300',1)]},'slow',[round(float(slowM(k,np.diag(S))),2) for k in ['reach45','near70','desc82']])
# gripper zero crossing on the approach path: dither averaged obs, velocity scaled
def calm(e,t,u=1.0,w_=4,held=False):
    o6=T['obs'][e,t-w_//2:t+w_//2]; return rebuild(T['obs'][e,t:t+1],o6[:,JP].mean(0)[None],u*o6[:,JV].mean(0)[None],np.zeros((1,7)),held)
for u in (1.,.67,.4):
    zc=[];xc=[]
    for e in range(100):
        if tA[e]<40: continue
        for t in range(50,tA[e]+4):
            if fwd(Wo,calm(e,t,u))[0,7]>0: zc.append(T['obs'][e,t,9]);xc.append(t-tA[e]);break
    print('u',u,'gripper crossing zoff mean %.4f sd %.4f p5 %.4f p95 %.4f; steps before closing mean %.1f (n %d)'%(np.mean(zc),np.std(zc),*np.percentile(zc,[5,95]),np.mean(xc),len(zc)))
# actual sign-run onset in training: last time command switched to sustained closing before grasp
on=[]
for e in range(100):
    if tA[e]<40: continue
    t=tA[e]
    while t>30 and T['actions'][e,t-1:t+1,7].mean()>0: t-=1
    on.append((T['obs'][e,t,9],tA[e]-t))
on=np.array(on); print('training sustained-close onset zoff mean %.4f sd %.4f, steps before w<.06 mean %.1f'%(on[:,0].mean(),on[:,0].std(),on[:,1].mean()))
# hold gripper on calm states across the hold, u=1
h=np.array([fwd(Wo,calm(e,t,1.,4,True))[0,7] for e in succ for t in range(140,490,50)]); print('calm hold gripper: mean %.2f p1 %.2f p5 %.2f frac<0 %.3f'%(h.mean(),*np.percentile(h,[1,5]),(h<0).mean()))
```