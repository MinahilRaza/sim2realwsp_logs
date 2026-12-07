HYPOTHESIS: The target environment has a 2-step action delay plus a weaker joint response, so the arm moves about 30% slower. Because the gripper closes on the policy's training-calibrated schedule, it grasps the cube too high (cube centre 1–2.5 cm below the grip site instead of about 0). The cube then ends up barely above, or below, the 4 cm success threshold, or slips out.

Run 44's data-driven step responses show the target is not a pure delay. The first velocity response after the 2-step dead time is about 0.048 vs 0.087 in training, steady-state velocity is about 0.70× (0.11 vs 0.154), and the rise is slower. That matches a joint controller with roughly half the stiffness: a critically damped kp 25 gives a first-step v ≈ 0.049, and steady-state velocity scales with √kp ≈ 0.71×. I treat this as an assumption, since I recall the robosuite controller form from memory. It explains the roughly 1.4× slower reach (118 vs 85 steps). Combined with run 42, the held cube sits lower in the hand in target (ep 2: −2.6 cm, which explains its 0.836 hold height). So I now examine the grasp moment: the eef–cube vertical offset and the descent velocity when the close command starts and when contact begins. If target grasps start with the eef higher on the cube than in training (while the arm is still descending), the timing/strength mismatch is the cause. If the offsets are equal at grasp onset, the cube must be slipping later during the hold, and the problem is elsewhere.

```python
def grasp_phase(D, idxs):
    rows=[]
    for e in idxs:
        o=D['obs'][e]; a=D['actions'][e]; r=D['rewards'][e]
        d=np.linalg.norm(o[:,F['gripper_to_cube_pos']],axis=1); reach=1-np.tanh(10*d)
        gg=np.zeros(500,bool); gg[:-1]=(2.25*r[:-1]-reach[1:]>0.12)&(r[:-1]<0.999)
        tg_=int(np.argmax(gg)) if gg.any() else None
        eef=o[:,F['eef_pos']]; cube=o[:,F['cube_pos']]; g2c=o[:,F['gripper_to_cube_pos']]
        # close command onset: first t where a7>0 for 5 consecutive steps
        c=a[:,7]>0; tc=None
        for t in range(495):
            if c[t:t+5].all(): tc=t;break
        rel=lambda t: round(float(cube[t,2]-eef[t,2]),4)
        vz=lambda t: round(float((eef[t+1,2]-eef[t-1,2])/0.1),3)
        z=cube[:,2]; tl=int(np.argmax(z>0.84)) if (z>0.84).any() else None
        rows.append(dict(ep=e,succ=int(D['success'][e]),tc=tc, rel_tc=rel(tc) if tc else None, vz_tc=vz(tc) if tc else None,
            dxy_tc=round(float(np.linalg.norm(g2c[tc,:2])),4) if tc else None,
            tgrasp=tg_, rel_g=rel(tg_+1) if tg_ else None, vz_g=vz(tg_+1) if tg_ else None,
            rel_min=round(float((cube[:,2]-eef[:,2])[max(0,(tc or 0)-30):(tc or 0)+30].max()),4),
            gq_g=round(float(o[tg_+1,F['gripper_qpos']][0]),4) if tg_ else None,
            rel_lift=rel(tl) if tl else None, rel_end=rel(499), tl=tl))
    return pd.DataFrame(rows).set_index('ep')
print("TARGET"); print(grasp_phase(tg,range(20)).to_string())
print("TRAIN"); print(grasp_phase(tr,range(20)).to_string())
```