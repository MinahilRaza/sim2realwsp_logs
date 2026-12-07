HYPOTHESIS: The target's rigid contacts break the sloppy learned grasps (pop-outs, wedges, deadlocks, slow slip); in the side-lying-cube deadlocks the halved tilt gain restores vertical motion, but the policy still neither opens nor moves laterally toward the cube, so some other input (residual tilt, lateral offset, or the side-lying quaternion's z/w components) keeps it out of its learned recovery routine.

The probe shows the escape is incomplete: in the four training closed-finger deadlocks the edited policy rises only until ~+1–2 cm and keeps a7 at +0.3–0.8 with zero lateral command toward the cube, unlike the ep0/ep8 recovery where opening starts once the gripper is ~5–6 cm above the cube with a small lateral offset; only target ep15 opens. Even full tilt removal (old Edit A) left a7 positive there, so the tilt input is not the sole blocker. I will now dissect the deadlock states counterfactually: (a) make the cube quaternion upright (x=y=0, z/w rescaled to a pure yaw), (b) remove the lateral offset (place the cube under the gripper), (c) neutralise the quaternion z/w scaling, and combinations, measuring a7, dz and the lateral command toward the cube under the current weights. Whichever manipulation turns the commands into the ep0-like recovery (a7 negative, descent toward the cube) identifies the blocking input and tells me whether a further input-pathway edit (e.g. normalising the quaternion reading) is feasible, or whether the side-lying case must be left to the partial fix.

```python
def upright(o):
    p=o.copy(); z,w=p[...,5],p[...,6]; n=np.sqrt(z*z+w*w)+1e-9; p[...,3]=0; p[...,4]=0; p[...,5]=z/n; p[...,6]=w/n; return p
def centre_lateral(o):
    p=o.copy(); p[...,0:2]=p[...,45:47]; p[...,7:9]=0; return p
def zw_scaled(o,f):  # rescale quat z,w magnitude
    p=o.copy(); p[...,5]*=f; p[...,6]*=f; return p
def report(nm,o,Wx=None):
    Wx=Wx or W; a=policy_act(Wx,o); dl=deef(a); g=o[:,7:10]
    tw=((dl[:,0]*g[:,0]+dl[:,1]*g[:,1])/np.maximum(np.linalg.norm(g[:,:2],axis=1),1e-6)/1000).mean()
    return "%-28s a7 %+.2f (f>0 %.2f) dz %+.2f toward %+.3f |arm| %.2f"%(nm,a[:,7].mean(),(a[:,7]>0).mean(),dl[:,2].mean(),tw,np.abs(a[:,:7]).mean())
for nm,o in [("tr57",otr[57,300:500]),("tr89",otr[89,400:500]),("tg15",otg[15,300:500]),("tr22",otr[22,400:500])]:
    print("==",nm,"quat",np.round(o[0,3:7],2),"g2c cm",np.round(o[0,7:10]*100,1))
    print("  ",report("as is",o)); print("  ",report("upright quat",upright(o))); print("  ",report("centred lateral",centre_lateral(o)))
    print("  ",report("upright+centred",centre_lateral(upright(o)))); print("  ",report("zw*1.41 only",zw_scaled(o,1.41))); print("  ",report("tilt x,y=0 only (keep z,w)",np.concatenate([o[:,:3],np.zeros((len(o),2)),o[:,5:]],1)))
    # with original weights for reference
    print("  ",report("ORIG weights, upright+centred",centre_lateral(upright(o)),Worig))
# what does the policy do in ep0-like recovery states if the cube were tilted 90deg? (reverse test)
o=otg[0,165:176].copy(); print("== ep0 recovery states (fingers closed, above cube)"); print("  ",report("as is",o))
oq=o.copy(); oq[:,3]=0.5; oq[:,4]=0.0; n=np.sqrt(oq[:,5]**2+oq[:,6]**2); oq[:,5]*=np.sqrt(0.75)/n; oq[:,6]*=np.sqrt(0.75)/n
print("  ",report("cube quat set to 60deg tilt",oq))
```