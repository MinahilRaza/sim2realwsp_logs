HYPOTHESIS: The target cube is larger and much heavier. Its unanticipated weight, a stable extra load with lift-equivalent ≈0.069, makes the policy's proportional height feedback sag ~0.9 cm during the carry. Adding that load as anticipation gated by grasp-mode unit 125 should restore the training carry height.

The cross-state regression of lift drive on height is meaningless: the training slope is ≈0 and the polyfit is ill-conditioned. Carry states differ in pose, grasp offset and velocity, so the across-episode spread hides the local feedback, and the "3.85 cm rise" prediction should be discarded. A valid prediction needs the policy's local response to a physically consistent raise of the same state. Next I will estimate from carry data the typical joint-space direction of vertical motion (Δq per metre of eef-z change, a regression on recorded steps). On target carry states I will build counterfactual states raised by Δz ∈ {0, ±0.25, …, +1.5 cm}, shifting joints with consistent sin/cos, eef_z and cube_z together. Then I will find the Δz at which the E1 policy's lift drive falls back to the original policy's recorded drive, which is the new equilibrium under the same load. A predicted rise of ~0.7-1 cm (back to the training carry height) would confirm the sag model; a much smaller rise would mean E1 is too weak.

```python
# typical joint direction for vertical motion during carry (train+target)
dQ=[];dZ=[]
for D,nE,P in [(tr,100,Pft),(tg,20,Pfg)]:
    for e in range(nE):
        o=D['obs'][e]; mm=(P[e,:-1]==2)&(P[e,1:]==2)
        dQ.append((o[1:,10:17]-o[:-1,10:17])[mm]); dZ.append((o[1:,47]-o[:-1,47])[mm])
dQ=np.concatenate(dQ); dZ=np.concatenate(dZ)
v=(dQ*dZ[:,None]).mean(0)/(dZ**2).mean()
print('dq per m of z:',v.round(2),' check Jz.v =',Jz@v)
def raise_states(O,dz):
    X=O.copy(); q=X[:,10:17]+v*dz; X[:,10:17]=q; X[:,17:24]=np.cos(q); X[:,24:31]=np.sin(q)
    X[:,47]+=dz; X[:,2]+=dz; return X   # g2c unchanged
Og2=tg['obs'].reshape(-1,60)[Pfg.reshape(-1)==2]; Ot2=tr['obs'].reshape(-1,60)[Pft.reshape(-1)==2]
Ot2=Ot2[np.random.default_rng(0).choice(len(Ot2),5000,replace=False)]
dzs=np.array([-0.005,0,0.0025,0.005,0.0075,0.01,0.0125,0.015,0.02])
for lab,O in [('target',Og2),('train',Ot2)]:
    L0=lift(policy_act(W0o,O)).mean()
    Lo=[lift(policy_act(W0o,raise_states(O,d))).mean() for d in dzs]
    Le=[lift(policy_act(WE1,raise_states(O,d))).mean() for d in dzs]
    print(lab,'orig L(dz):',np.round(Lo,4)); print(lab,'E1   L(dz):',np.round(Le,4))
    zeq=np.interp(-L0,-np.array(Le),dzs)  # where E1 lift equals original equilibrium lift (L decreasing in dz)
    print(lab,' predicted rise of equilibrium under E1: %.2f cm'%(zeq*100))
```