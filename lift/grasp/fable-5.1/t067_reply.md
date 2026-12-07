HYPOTHESIS: The target's rigid contacts break the sloppy learned grasps (pop-outs, wedges, deadlocks, slow slip); side-lying cubes saturate the tilt inputs and freeze the policy, which the halved tilt gain should relieve while preserving the squeeze response in tilted holds.

The s=0.5 scaling keeps B's lift commands in the asymmetric episodes (ep6 +1.09, ep16 +1.13, ep18 +0.31 mm/step), reduces the training-hold footprint relative to zeroing (mean |Δa_arm| 0.061 vs 0.088, gripper flips 1.5% vs 3.2%), and is saved as the new Edit A'. What remains uncertain is whether the unfrozen deadlock states actually lead to a regrasp: in the training side-lying deadlocks with closed fingers (ep22/57/65/89) the policy now rises slowly but still commands closing, and in the open-finger deadlocks (ep84/86, fingers fully open next to a side-lying cube) it is unclear whether it approaches. I will probe this with counterfactual virtual raises (+1/+2/+3 cm, consistent joints/eef/cube-relative heights) of the closed-finger deadlock states to see whether the gripper command turns to opening at some height (as in the ep0/ep8 recoveries, where opening started at g2c_z ≈ −5 to −6.5 cm), and examine the commands in the open-finger deadlock states (direction of lateral command relative to the cube, descent, closing tendency). Opening within a few cm of rise and approach-directed commands in ep84/86 would support the escape; persistent closing would mean the side-lying case is only partially fixed.

```python
def virtual_raise_full(o,dh):  # raise arm by dh: joints, eef z, g2c_z (cube fixed on table)
    p=o.copy(); p[...,10:17]+=Jz*dh; p[...,17:24]=np.cos(p[...,10:17]); p[...,24:31]=np.sin(p[...,10:17]); p[...,47]+=dh; p[...,9]-=dh; return p
print("closed-finger deadlocks: a7 and dz vs virtual raise (cube fixed)")
for nm,o in [("tr22",otr[22,400:500]),("tr57",otr[57,300:500]),("tr65",otr[65,300:500]),("tr89",otr[89,400:500]),("tg15",otg[15,300:500])]:
    row=["%s eef z %.3f g2c %s"%(nm,o[0,47],np.round(o[0,7:10]*100,1))]
    for dh in [0,0.01,0.02,0.03,0.05]:
        a=policy_act(W,virtual_raise_full(o,dh)); row.append("+%dcm: a7 %+.2f dz %+.2f"%(dh*100,a[:,7].mean(),deef(a)[:,2].mean()))
    print(" | ".join(row))
# recovery reference: ep0 t160-175 states (fingers closed, rising) a7 vs g2c_z
o=otg[0,158:176]; a=policy_act(W,o); print("ep0 recovery ref: g2c_z(cm)",np.round(o[:,9]*100,1)); print("                  a7      ",np.round(a[:,7],2))
# open-finger deadlocks ep84, ep86: commands relative to cube
for e,(ta,tb) in [(84,(150,500)),(86,(150,500))]:
    o=otr[e,ta:tb]; a0=policy_act(Worig,o); a1=policy_act(W,o); g=o[:,7:10]
    for nm,a in [("orig",a0),("edit",a1)]:
        dl=deef(a); toward=(dl[:,0]*g[:,0]+dl[:,1]*g[:,1])/np.maximum(np.linalg.norm(g[:,:2],axis=1),1e-6)/1000  # mm/step toward cube (xy)
        print("tr%d %s: fingers %s, g2c mean %s cm, eef z %.3f | cmd toward cube %+.3f mm/step, dz %+.2f, a7 %+.2f f>0 %.2f"%(e,nm,np.round(o[0,56:58],3),np.round(g.mean(0)*100,1),o[:,47].mean(),toward.mean(),dl[:,2].mean(),a[:,7].mean(),(a[:,7]>0).mean()))
```