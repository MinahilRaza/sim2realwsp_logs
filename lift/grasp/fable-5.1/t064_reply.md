HYPOTHESIS: The target's rigid contacts (fingers stop at the cube surface instead of sinking in as in training) break the sloppy learned grasps: diagonal/off-centre grasps pop out or wedge, leaving the network in unseen input states (asymmetric fingers, cube on its side) where it stops acting, and even clean holds carry the cube ~1 cm lower with slow slip, eroding the success margin.

The consolidated check is mostly as intended: approach untouched (0.0–0.4% of steps changed >0.1), changes concentrate in stuck/recovery states (87%/76% of steps >0.3) and the six side-lying-cube training deadlocks now get upward/opening commands. But two details need attention before I accept the hold-phase footprint: in target ep1 the late hold (t359–499, the lowest-margin episode) shows the gripper command falling from 0.38 to 0.06 on average, and the lift phase in the target has 37% of steps changed >0.3 (mean |Δa_arm| 0.14). I will attribute these changes to the individual edits (A: tilt cue removal, B: finger symmetrisation, C: eef_z shift) by evaluating the four nested weight sets on exactly those steps, reporting a7 mean and sign fraction, the predicted dz, and the cube tilt/finger asymmetry present there. If the a7 drop in ep1 comes from Edit A reacting to a tilted-but-held cube (a legitimate input the policy used in training holds), I may need to restrict A rather than zero the tilt columns; if it comes from C, I may reduce the shift.

```python
WA={n:load_original(n) for n in NAMES}; WA['W0']=W0A
WAB2=dict(WA); WAB2['W0']=W0AB; WAB2['b0']=b0AB
sets=[("orig",Worig),("A",WA),("A+B",WAB2),("A+B+C",W)]
def tilt_deg(o): return np.degrees(2*np.arcsin(np.clip(np.linalg.norm(o[...,3:5],axis=-1),0,1)))
for e,(ta,tb) in [(1,(359,500)),(2,(377,500)),(19,(297,500)),(12,(200,500))]:
    o=otg[e,ta:tb]; print("TARGET ep%d t%d-%d: tilt mean %.1f deg (quat x,y mean %s), asym %.4f, cube z %.3f, eef z %.3f"%(e,ta,tb,tilt_deg(o).mean(),np.round(o[:,3:5].mean(0),3),np.abs(o[:,56]+o[:,57]).mean(),o[:,2].mean(),o[:,47].mean()))
    for nm,Wx in sets:
        a=policy_act(Wx,o); print("   %-6s a7 mean %+.2f frac>0 %.2f | pred dz %+.2f | lateral cmd %s"%(nm,a[:,7].mean(),(a[:,7]>0).mean(),deef(a)[:,2].mean(),np.round(deef(a)[:,:2].mean(0),2)))
# lift phase in target: which edit changes it?
L=np.concatenate([otg[e,grasp_stats(otg,atg,e)['first_lift']-5:grasp_stats(otg,atg,e)['first_lift']+15] for e in range(20) if grasp_stats(otg,atg,e)['first_lift']>0])
print("TARGET lift-phase steps n=%d: tilt mean %.1f deg, asym %.4f"%(len(L),tilt_deg(L).mean(),np.abs(L[:,56]+L[:,57]).mean()))
a_prev=None
for nm,Wx in sets:
    a=policy_act(Wx,L); print("   %-6s pred dz %+.2f a7 %.2f%s"%(nm,deef(a)[:,2].mean(),a[:,7].mean()," | mean|da| vs prev %.3f"%np.abs(a-a_prev).mean() if a_prev is not None else "")); a_prev=a
# training impaled holds: tilt distribution in hold, and how A changes hold a7
Hq=otr[:,200:500].reshape(-1,60); tl=tilt_deg(Hq)
print("TRAIN hold tilt pct 50/90/99: ",np.round(np.percentile(tl,[50,90,99]),1))
for nm,Wx in sets[:2]:
    a=policy_act(Wx,Hq); print("   %-6s train hold a7 mean %+.2f frac>0 %.2f ; in tilt>10deg steps: a7 %+.2f frac>0 %.2f (n=%d)"%(nm,a[:,7].mean(),(a[:,7]>0).mean(),a[tl>10,7].mean(),(a[tl>10,7]>0).mean(),(tl>10).sum()))
```