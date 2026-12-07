HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's approach is tuned to the training carton's top (descent profile and close timing from proprioception and dynamics), so in about half of target initial states the fingers first close above the shorter carton's top.

Holding frames already include about 16% "open" commands in the original policy. These are harmless because the gripper integrates the command sign and the finger target stays well below carton width while closes dominate. F1 (−1.0) adds 9–14 percentage points of open steps while holding. F2 adds only 2–5 points but changes joint actions while holding by 0.07–0.17, the intended lowering of the hand. What matters for F1 is whether the extra open steps push the integrated finger target past carton width (about 21 mm) before the carton is over its compartment, i.e. a premature drop. I will compute, on the recorded post-lift command sequences, the integrated finger target under each candidate's sign commands. I will record the step at which it would first exceed 21 mm (release) and whether the carton was already over the compartment then. Releases that still happen over the compartment, within a few steps of the original, would make the candidate safe after the grasp; releases before carry would rule it out or limit its strength.

```python
def release_analysis(D, Wc, tf=None, shift=0.0, label=''):
    O=D['obs']; P=D['phases']; out=[]
    for i in range(O.shape[0]):
        lift=D['phase_first_step'][i,2]
        if lift<0: continue
        o=O[i,lift:]; oi=tf(o) if tf is not None else o
        x,_,_,_,_,pre=policy_forward(Wc,oi); s=np.sign(pre[:,7]+shift)
        x0,_,_,_,_,pre0=policy_forward(Worig,o); s0=np.sign(pre0[:,7])
        def rel(sg):
            y=0.0
            for k,v in enumerate(sg):
                y=np.clip(y-FK_K*v,0,0.04)
                if y>0.021: return k
            return len(sg)
        r0=rel(s0); r1=rel(s)
        carry0=P[i,lift+min(r0,len(s)-1),3]; carry1=P[i,lift+min(r1,len(s)-1),3]
        over1 = P[i,lift+min(r1,len(s)-1),3] or P[i,lift+min(r1,len(s)-1),4]
        out.append([i,r0,r1,carry0,over1])
    out=np.array(out)
    d=out[:,2]-out[:,1]
    print(f'{label:24s} n {len(out)} release step shift median {np.median(d):+.0f} p10 {np.percentile(d,10):+.0f} | released earlier by >5 steps: {(d<-5).mean():.2f} | orig release over compartment {out[:,3].mean():.2f} -> new {out[:,4].mean():.2f}')
    return out
for name,D in [('TRAIN',tr),('TARGET',tg)]:
    print(name)
    for sh in [-0.3,-0.6,-1.0,-1.5]: release_analysis(D,Worig,shift=sh,label=f'F1 {sh}')
    for dzh in [0.036,0.07]: release_analysis(D,Worig,tf=lambda o,d=dzh:remap_h(o,d),label=f'F2 {dzh}')
```