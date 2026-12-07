HYPOTHESIS: The target's rigid contacts break the sloppy learned grasps (pop-outs, wedges, deadlocks, slow slip); the side-lying-cube deadlocks are closed-loop fixed points of the static arm where the policy's recovery routine (vigorous rise, then open and re-approach) is not triggered because it was learned on moving states — the tilt saturation only adds to that.

The dissection shows that neither the tilt nor the lateral offset nor the quaternion scaling is the sole blocker: with upright quaternion and centred cube the original weights still keep the gripper closed in tr57/tr22 (a7 +0.24/−0.02) while tr89/tg15 open, and the common feature of the non-recovering states is a static arm at ≈0.87 m with weak upward commands that die out within +1–2 cm, whereas the real ep0/ep8 recoveries rise at ~2 mm/step to 0.888 before opening. I will test whether the recovery is velocity-gated: adding joint velocities consistent with an upward eef motion of 1–2 mm/step (from the lift-phase kinematic fit) to the deadlock observations should, if the policy has positive velocity feedback, increase its upward command and push a7 toward opening; I also check the same manipulation on the ep0 recovery states for consistency. Positive feedback would mean the slow rise produced by the edits can snowball into the learned recovery; no feedback would mean the side-lying case remains only partially fixed and I should stop investing in it.

```python
def with_rise_velocity(o,v_mm_per_step):
    p=o.copy(); v=v_mm_per_step/1000*20.0  # m/s
    p[...,31:38]=Jz*v; p[...,38:45]=0.0; return p
print("joint_vel norm stds:",np.round(std[31:38],3)," Jz*0.04 m/s:",np.round(Jz*0.04,3))
for nm,o in [("tr57",otr[57,300:500]),("tr22",otr[22,400:500]),("tr65",otr[65,300:500]),("tr89",otr[89,400:500]),("tg15",otg[15,300:500])]:
    row=[nm]
    for v in [0,0.5,1,2,3]:
        a=policy_act(W,with_rise_velocity(o,v)); row.append("v=%.1f: dz %+.2f a7 %+.2f"%(v,deef(a)[:,2].mean(),a[:,7].mean()))
    print(" | ".join(row))
# sanity: ep0 recovery states actual velocities and policy response if velocities zeroed
o=otg[0,160:176]; a=policy_act(W,o); a0v=policy_act(W,with_rise_velocity(o,0))
print("ep0 recovery: actual eef rise %.2f mm/step; policy dz %+.2f a7 %+.2f ; with velocities zeroed: dz %+.2f a7 %+.2f"%(np.diff(o[:,47]).mean()*1000,deef(a)[:,2].mean(),a[:,7].mean(),deef(a0v)[:,2].mean(),a0v[:,7].mean()))
# also in deadlock states: raise by 1cm AND add velocity 1mm/step (simulating the state after a few steps of rising)
for nm,o in [("tr57",otr[57,300:500]),("tr22",otr[22,400:500])]:
    for dh in [0.01,0.02]:
        a=policy_act(W,with_rise_velocity(virtual_raise_full(o,dh),1.0)); print("%s raised %+.0fcm with v=1: dz %+.2f a7 %+.2f"%(nm,dh*100,deef(a)[:,2].mean(),a[:,7].mean()))
```