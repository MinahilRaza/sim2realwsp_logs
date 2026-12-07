HYPOTHESIS: Beyond the deadlock/asymmetry modes, the target's rigid contacts erode the success margin during the hold (cube hangs 1–2 cm below the grip site and slips slowly, eef held at ≈0.862 m), so a hold-height increase is desirable; whether a perceptual eef_z shift achieves it depends on how much of the policy's height regulation runs through eef_z versus the joint-angle cues.

The eef_z shift produces a clean linear hold-phase response (+0.075 mm/step per cm, a7 sign fraction unchanged, approach/descent commands changed by <0.02 mm/step), but the equilibrium height gain equals shift × G_eef/G_tot, where G_tot is the policy's total restoring gain to an actual height change (all inputs moving consistently); the lift phase suggests G_tot could be several times larger than the eef_z pathway alone (the lift command decays by ~2 mm/step over a 3.5 cm rise). I now estimate G_tot directly: from the lift phase I fit how each joint angle changes per cm of eef rise (a kinematic data model, interpretation only), then apply a consistent +1 cm/−1 cm virtual raise to joint positions (with cos/sin), eef_z and cube_z on the hold states and read the command change. If G_tot ≈ 0.1–0.2 mm/step per cm, a −2 cm eef_z shift would raise the hold by ~1–1.5 cm and is worth saving; if G_tot ≥ 0.5, the shift buys only millimetres and I will instead consider shifting the joint-cue pathway or leave the height alone.

```python
# kinematic data model: joint angle change per m of eef z rise during lift (t 100..140), within-episode differences
dq=[];dzz=[]
for e in range(100):
    o=otr[e,100:140]; dq.append(np.diff(o[:,10:17],axis=0)); dzz.append(np.diff(o[:,47]))
dq=np.vstack(dq); dzz=np.concatenate(dzz)
Jz=np.array([np.polyfit(dzz,dq[:,j],1)[0] for j in range(7)])  # rad per m of eef z
r2=[np.corrcoef(dzz,dq[:,j])[0,1]**2 for j in range(7)]
print("dq/dz (rad per m):",np.round(Jz,2)," R2:",np.round(r2,2))
def virtual_raise(o,dh):
    p=o.copy(); p[...,10:17]+=Jz*dh; p[...,17:24]=np.cos(p[...,10:17]); p[...,24:31]=np.sin(p[...,10:17]); p[...,47]+=dh; p[...,2]+=dh; return p
a_h=policy_act(W,Hs); b=deef(a_h)[:,2].mean()
for dh in [-0.02,-0.01,0.01,0.02]:
    a1=policy_act(W,virtual_raise(Hs,dh)); print("virtual raise %+.2f m: hold dz cmd %+.3f (base %+.3f) -> G_tot %.3f mm/step per cm ; a7 %.2f"%(dh,deef(a1)[:,2].mean(),b,(deef(a1)[:,2].mean()-b)/(dh*100),a1[:,7].mean()))
# decompose: joints only
for dh in [-0.01,0.01]:
    p=Hs.copy(); p[:,10:17]+=Jz*dh; p[:,17:24]=np.cos(p[:,10:17]); p[:,24:31]=np.sin(p[:,10:17]); a1=policy_act(W,p)
    print("joints-only raise %+.2f: dz cmd %+.3f -> gain %.3f per cm"%(dh,deef(a1)[:,2].mean(),(deef(a1)[:,2].mean()-b)/(dh*100)))
# same on training holds
a_t=policy_act(W,Htr); bt=deef(a_t)[:,2].mean()
for dh in [-0.01,0.01]:
    a1=policy_act(W,virtual_raise(Htr,dh)); print("TRAIN virtual raise %+.2f: G_tot %.3f per cm"%(dh,(deef(a1)[:,2].mean()-bt)/(dh*100)))
```