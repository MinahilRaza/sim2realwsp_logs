HYPOTHESIS: The target handle has a strong spring centring it at 0, or much more stiffness/friction. At first contact the lever no longer yields upward (negative angle) to let the fingers slip around it, so the policy never gets the lever between its fingers. It then presses the lever down from outside, loses it as the restoring torque grows with angle, and never reaches the pulling phase.

Finger asymmetry shows the grasp is different from the start. In training the lever is between the fingers and deflects one of them 5-18 mm through the whole turn (98% of steps at 0.2-0.5 rad). In target failures there is zero asymmetry at any handle angle, even while the handle turns at a training-like rate early on. The two target successes are the cases where the lever did get between the fingers (episode 1: 6-22 mm from t=98). At first contact, training handles are pushed to negative angles (episode 0: -0.05), while target handles stay at 0.

Next I will check how far the handle goes negative in each environment, and whether target negative excursions are blocked or quickly restored. A training handle that goes negative easily and a target handle that essentially never does would confirm a centring spring or stiffer joint that blocks the "lever yields, fingers wrap around it" step. That would also explain the spring-back and the progressive slowing.

```python
for name,o in [('train',otr),('target',otg)]:
    h=o[:,:,hq][...,0]
    print(name,'min hq per ep', h.min(1).round(3)[:20])
    print(name,'frac steps hq<-0.01', (h<-0.01).mean().round(4), ' hq<-0.03', (h<-0.03).mean().round(4))
# in train, timing: is negative excursion followed by asym (lever between fingers)?
negfirst=[]; 
for e in range(100):
    h=otr[e,:,hq][:,0]; a_=np.abs(asym(otr)[e])>0.002
    tneg = np.argmax(h<-0.01) if (h<-0.01).any() else -1
    tas = np.argmax(a_) if a_.any() else -1
    tturn = np.argmax(h>0.1) if (h>0.1).any() else -1
    negfirst.append((tneg,tas,tturn))
nf=np.array(negfirst)
print('train eps with neg excursion before turning >0.1:', np.mean([(n>=0)&(n<t) for n,a,t in nf if t>=0]).round(2),
      ' eps with asym before turn:', np.mean([(a>=0)&(a<t+5) for n,a,t in nf if t>=0]).round(2))
print('train min hq before turning (eps 0-19):', [round(float(otr[e,:max(nf[e,2],1),hq].min()),3) for e in range(20)])
```