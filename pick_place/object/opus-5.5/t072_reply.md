HYPOTHESIS: The carton is about 3.7 cm shorter. The policy's approach is tuned to the training carton's top: its descent follows proprioception and its close onset follows arm-deceleration and finger-feedback cues, so in about half of target initial states the fingers first close above the shorter carton's top.

The robustness grid favours combining the physically derived perception remap with a small gripper reluctance. A (F2 3.7 cm + F1 −0.3) gives 82% good first closes with 5% above the top at the target height. A′ (F1 −0.5) gives 88%/2%, and both stay well above baseline across half-heights from 5.0 to 8.1 cm and depth criteria of 1.0–2.0 cm. B (F2 7 cm) is similar at the target height but lowers the carry by 7 cm. C (F1 −1.0 alone) leaves 12% above the top and advances releases. The deciding question for A versus A′ is the release risk of the gripper shift once combined with F2. I will run the open-loop release analysis for both on recorded post-lift sequences. It gives the change in release step and whether the carton, at the recorded position, is over its compartment at the new release step versus the original one. Release-step changes of about 1–2 steps, with an unchanged share of releases over the compartment, would make the stronger A′ acceptable. A clear drop in that share would favour A.

```python
def release_analysis2(D, tf=None, shift=0.0, label=''):
    O=D['obs']; out=[]
    for i in range(O.shape[0]):
        lift=D['phase_first_step'][i,2]
        if lift<0: continue
        o=O[i,lift:]; oi=tf(o) if tf is not None else o
        pre=policy_forward(Worig,oi)[5][:,7]+shift; pre0=policy_forward(Worig,o)[5][:,7]
        def rel(sg):
            y=0.0
            for k,v in enumerate(np.sign(sg)):
                y=np.clip(y-FK_K*v,0,0.04)
                if y>0.0245: return k
            return len(sg)-1
        r0=rel(pre0); r1=rel(pre)
        def over(k):
            m=o[k,7:10]; return (m[0]>-0.095)&(m[0]<0.10)&(m[1]>0.035)&(m[1]<0.28)
        out.append([r1-r0, over(r0), over(r1)])
    out=np.array(out,float)
    print(f'{label:26s} n {len(out)} release shift median {np.median(out[:,0]):+.0f} p10 {np.percentile(out[:,0],10):+.0f} p90 {np.percentile(out[:,0],90):+.0f} | >5 early {(out[:,0]<-5).mean():.2f} | over compartment orig {out[:,1].mean():.2f} new {out[:,2].mean():.2f}')
for name,D in [('TRAIN',tr),('TARGET',tg)]:
    print(name)
    release_analysis2(D,label='BASE (identity)')
    release_analysis2(D,tf=lambda o:remap_h(o,DZH,dzm=DZM),label='F2 .037')
    release_analysis2(D,tf=lambda o:remap_h(o,DZH,dzm=DZM),shift=-0.3,label='A  F2+F1 -0.3')
    release_analysis2(D,tf=lambda o:remap_h(o,DZH,dzm=DZM),shift=-0.5,label="A' F2+F1 -0.5")
    release_analysis2(D,shift=-1.0,label='C  F1 -1.0')
```