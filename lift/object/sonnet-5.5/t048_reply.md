HYPOTHESIS: The policy's lateral problem might be partly a controller effect, not only a weak policy gain. Realised y motion is only 0.027× the commanded y step, against 0.16× for x and z, and that is suspicious.

If joints responded identically, as they would under a mass-matrix-decoupled joint controller, every Cartesian axis would show the same factor. The discrepancy suggests that some joints, perhaps those producing y motion (joint 0, joint 4), respond differently, or that there is a y-specific disturbance. I will regress the realised joint displacement on the commanded 0.05·a per joint, and then the realised y displacement on the per-joint contributions J[1,i]·dq_i, to see which joints realise their commands. This decides whether a y-gain edit has any chance of acting: if joints 0 and 4 barely move per command, then the policy's lateral correction is a controller-limited gain, and scaling the policy's output on those joints is what "how strongly it acts" means here.

```python
dq = Otr[:,1:,10:17]-Otr[:,:-1,10:17]
dqg = Otg[:,1:,10:17]-Otg[:,:-1,10:17]
for nm,O,D,A in (('train',Otr,dq,Atr),('target',Otg,dqg,Atg)):
    ap = np.zeros(D.shape[:2],bool); ap[:,5:70]=True; ap&=(A[:,:-1,7]<0)
    out=[]
    for i in range(7):
        x=0.05*A[:,:-1,i][ap]; y=D[...,i][ap]
        sl,ic=np.polyfit(x,y,1); out.append((i,round(sl,3),round(np.corrcoef(x,y)[0,1],2), round(np.abs(x).mean(),4)))
    print(nm,'per-joint (i, realised/commanded slope, corr, mean|0.05a|):',out)
# per-joint contribution to y: J[1,i]*dq_i vs J[1,i]*0.05*a_i : mean abs
Jt = Jtr[:,:-1]; ap = np.zeros(dq.shape[:2],bool); ap[:,5:70]=True; ap&=(Atr[:,:-1,7]<0)
print('mean |J1i*0.05a_i| (mm):', np.round(1000*np.abs(Jt[...,1,:]*0.05*Atr[:,:-1,:7])[ap].mean(0),3))
print('mean |J1i*dq_i|  (mm):', np.round(1000*np.abs(Jt[...,1,:]*dq)[ap].mean(0),3))
print('mean J1i*0.05 a_i (signed, mm):', np.round(1000*(Jt[...,1,:]*0.05*Atr[:,:-1,:7])[ap].mean(0),3))
print('mean J1i*dq_i (signed, mm):', np.round(1000*(Jt[...,1,:]*dq)[ap].mean(0),3))
print('sum commanded y mean', 1000*(Jt[...,1,:]*0.05*Atr[:,:-1,:7]).sum(-1)[ap].mean(), ' realised y mean', 1000*(Otr[:,1:,46]-Otr[:,:-1,46])[ap].mean(), ' sum J dq', 1000*(Jt[...,1,:]*dq).sum(-1)[ap].mean())
```