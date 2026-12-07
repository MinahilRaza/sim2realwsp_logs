HYPOTHESIS: The target gripper's ramp is about 3x slower. Slow finger closure reads as nearly stopped, so the policy weakens its descend-while-closing drive. The arm decelerates early and its lift latch fires before the fingers reach the carton. The 20-step opening delay is a secondary amplifier, and only after disturbed carries.

Run 60 shows that the continued rise in the seed 4 and 17 target carries is not a reaction to how the carton sits in the hand. Moving the carton to a normal grip offset in milk_to_eef or milk z changes dz by only 0-7 mm/step, in the same direction, and a7 by under 0.4. The prolonged lift is carried by arm state. So deep grips from Fix A are not a demonstrated cause of late release. Seed 17 also had a normal 4.9 cm grip and still released late.

What remains is to estimate whether Fix A's "keep descending until contact" behaviour pays off. I'll use the original target rollouts as an observational test. I classify each episode's first real closing attempt as "contact before lift" or "lift before contact", and compare grasp and success rates. Next I count how many lift-before-contact episodes Fix A flips to holding at the decisive step. If contact-before-lift episodes succeed much more often, that supports Fix A's direction and gives a rough predicted gain. If both types do about equally, the grasp-timing story is weaker than I think.

```python
def first_attempt_type(O,P,e,vthr=-0.01):
    o=O[e]; w=o[:,60]-o[:,61]; v=o[:,62]-o[:,63]
    vz=np.zeros(500); vz[1:]=np.diff(o[:,51])*1000
    for t in range(1,470):
        if v[t]<vthr and w[t]>0.06:
            # require sustained closing >=3 steps
            if not (v[t:t+3]<vthr).all(): continue
            tk=None
            for u in range(t+1,min(t+60,499)):
                if v[u]>vthr/4: tk=u;break
            tl=None
            for u in range(t,min(t+60,495)):
                if (vz[u+1:u+4]>0.5).all(): tl=u;break
            typ='contact_first' if (tl is None or (tk is not None and tk<=tl+1)) else 'lift_first'
            return t,tk,tl,typ,round(float(w[tk]),3) if tk else None
    return None
rows=[]
for e,s in enumerate(seeds_tg):
    r=first_attempt_type(tg['obs'],tg['phases'],e)
    rows.append((s,)+(r if r else (None,)*5)+(bool(tg['phase_first_step'][e][1]>=0),bool(tg['success'][e])))
dft=pd.DataFrame(rows,columns=['seed','tc','tk','tl','type','w_stop','grasp','success'])
print(dft.to_string())
print(dft.groupby('type')[['grasp','success']].agg(['mean','size']))
rows=[]
for s in range(100):
    r=first_attempt_type(tr['obs'],tr['phases'],s,-0.03)
    if r: rows.append((s,)+r+(bool(tr['phase_first_step'][s][1]>=0),bool(tr['success'][s])))
dfr=pd.DataFrame(rows,columns=['seed','tc','tk','tl','type','w_stop','grasp','success'])
print('TRAIN'); print(dfr.groupby('type')[['grasp','success']].agg(['mean','size']))
```