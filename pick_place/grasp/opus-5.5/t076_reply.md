HYPOTHESIS: The target gripper's command ramp is about 2.6-3.1x slower in both directions. In the original policy the slow finger closing reads as nearly stopped, so the arm's lift latch fires before the fingers reach the carton. In addition, gripper-command sign blips during closing, harmless with the fast training ramp, stop the slow target fingers mid-way.

Run 74 shows that in seeds 10 and 14 the "stall" is not a separate failure. a7 dithers during the descent; with the slow ramp each negative step stops the fingers (0.062 in seed 10; 0.056 in seed 14 after blips of -0.17 and -1.0). The lift latch then commits (a7 jumps to +1, Fix A pre-clip +5.8) at width 0.06. The arm rises 2-5 cm while the fingers finish closing and they close on nothing (0.003-0.009). At seed 10's commit step, Fix A holds (dz -20.6 against the original's +3.5), so A may rescue it. The blips themselves are unaffected by A.

To see whether the blip mechanism has a clean, separable pathway, I will measure a7's dependence on joint_acc. I replace the joint_acc inputs with their training mean and compare a7 across closing-window blip states, close-onset states, carry and release-onset states. If removing joint_acc eliminates most closing blips but leaves close onset and release unchanged, a targeted attenuation could be justified. If it also moves close onset or release, the pathway is shared and I leave it alone.

```python
mu=NORM['obs_mean'] if 'obs_mean' in NORM else mean
def a7_noacc(W,obs):
    oo=obs.copy(); oo[:,42:49]=mu[42:49]; return acts(W,oo)[:,7]
# 1 closing-window states in target
a7c=acts(Wc,otg)[:,7]; a7c_n=a7_noacc(Wc,otg)
print('target closing window: frac a7<0 with acc %.3f, without acc %.3f'%((a7c<0).mean(),(a7c_n<0).mean()))
# 2 release onset states (orig release onsets) and the 5 steps before, both envs
def rel_states(O,P,E):
    S=[];L=[]
    for e in E:
        r=release_onset_under(Wo,O,P,e)
        if r is None or r[1] is None: continue
        for dt_ in range(-5,3):
            S.append(O[e,r[1]+dt_]); L.append(dt_)
    return np.array(S),np.array(L)
for nm,O,P,E in [('tg',TGO,TGP,range(20)),('tr',TRO,TRP,range(100))]:
    S,L=rel_states(O,P,E); a=acts(Wc,S)[:,7]; an=a7_noacc(Wc,S)
    print(nm,'release window: sign(a7) by dt with acc',[round(float((a[L==d]<0).mean()),2) for d in range(-5,3)],' no acc',[round(float((an[L==d]<0).mean()),2) for d in range(-5,3)])
# 3 close onset: first step a7>0 after open approach, sign agreement in 5 steps before/after
def close_states(O,A,E):
    S=[];L=[]
    for e in E:
        a=A[e,:,7]; w=O[e,:,60]-O[e,:,61]
        c=np.where((a>0)&(w>0.075))[0]
        if len(c)==0 or c[0]<6: continue
        for dt_ in range(-5,3): S.append(O[e,c[0]+dt_]); L.append(dt_)
    return np.array(S),np.array(L)
for nm,O,A_,E in [('tg',TGO,TGA,range(20)),('tr',TRO,TRA,range(100))]:
    S,L=close_states(O,A_,E); a=acts(Wc,S)[:,7]; an=a7_noacc(Wc,S)
    print(nm,'close onset: frac a7>0 by dt with acc',[round(float((a[L==d]>0).mean()),2) for d in range(-5,3)],' no acc',[round(float((an[L==d]>0).mean()),2) for d in range(-5,3)])
```