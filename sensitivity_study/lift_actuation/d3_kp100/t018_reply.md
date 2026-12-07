HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the high-gain feedback directions of the policy into a 10-16 step limit cycle that disturbs the grasp and swings the gripper command open.

Velocity lead does not help. Lead alone is unstable in every calm-hold state, and lead 0.15 on top of the detuning destabilises half of the calm-hold states, so the edit should be gain reduction and not anticipation. In hold the gripper command stays positive for every width from 0.02 to 0.06, so the hold gripper is safe. Near the grasp there is a weak negative dependence on width and a positive one on closing speed. A partly closed hand at a too-shallow height could therefore be told to reopen, which makes the descent speed during closing matter. I will compute the height at which a closed, stationary gripper (width 0.045) keeps a positive close command along the approach. I will compare that with where the candidate's descent speed puts the hand at contact, to choose the joint 1 and 3 scales on physical grounds.

```python
import functools
def zcross(width,vel,u,upper=4):
    zc=[]
    for e in range(100):
        if not 40<tA[e]<450: continue
        for t in range(50,tA[e]+upper):
            ob=gw(calm(e,t,u,4,False),width,vel)
            if fwd(Wo,ob)[0,7]>0: zc.append(T['obs'][e,t,9]);break
        else: zc.append(np.nan)
    return np.array(zc)
for nm,(wd,v_) in {'open .08':(.08,0),'closed .045 still':(.045,0),'closed .045 closing':(.045,.1),'closed .06 still':(.06,0)}.items():
    z=zcross(wd,v_,.6); print('%-20s crossing zoff: mean %.4f sd %.4f p90 %.4f nan(never) %d of %d'%(nm,np.nanmean(z),np.nanstd(z),np.nanpercentile(z,90),np.isnan(z).sum(),len(z)))
# descent speed of eef per step in training just before the grasp
dz=np.array([T['obs'][e,tA[e]-12:tA[e]-4,47] for e in succ]); print('train descent mm/step',(-np.diff(dz,axis=1).mean()*1000).round(2))
# when does the arm start lifting in training relative to closing, and contact width
ct=[(first(T['obs'][e,tA[e]:tA[e]+20,47]-T['obs'][e,tA[e],47]>0.004)) for e in succ]; print('steps from w<.06 to rising 4mm (train): ',np.mean(ct).round(1))
for nm,S in {'pj10 j1=.6':Sv(10,.6),'pj10 j1=.7,j3=.6':(lambda s:(s.__setitem__(1,.7),s.__setitem__(3,.6),s)[2])(Sv(10,.6)),'pj10 j1=.8,j3=.6':(lambda s:(s.__setitem__(1,.8),s.__setitem__(3,.6),s)[2])(Sv(10,.6)),'pj13 j1=.6':Sv(13,.61)}.items():
    M=np.diag(S); print(nm,S.round(2),'slow',[round(float(slowM(k,M)),2) for k in ['reach45','near70','desc82']],end=' ')
    for s in ('train calm hold','train grasp/lift'): 
        r=radii(sets[s][0],sets[s][1],M,3); r4=radii(sets[s][0],sets[s][1],M,4); print(s,'d3 med %.3f p95 %.3f unst %.3f d4 unst %.3f'%(np.median(r),np.percentile(r,95),(r>1.005).mean(),(r4>1.005).mean()),end=' ; ')
    print()
```