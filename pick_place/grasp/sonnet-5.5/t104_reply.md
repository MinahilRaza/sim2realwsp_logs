HYPOTHESIS: The target gripper's integrated command runs about 3x slower, while the policy times its gripper commands for the fast gripper. After the close command, it switches from closing mode (descend and pull) to lift/carry mode on an internal arm-state clock (about 6–8 steps) without checking whether the fingers have reached the carton. In the target the fingers are still in transit at that point (gap about 6.6 cm), so it lifts and carries with open fingers and tips the carton. Release has the matching lag.

Run 102 found no single second-layer unit that cleanly marks the 4–10 steps before the close; the top candidates are saturated and active elsewhere. A clean single-unit close-lead gate therefore does not exist. I'm dropping that route, along with the uniform bias (run 99).

The remaining cause-level option is to change what the mode switch reads. In training, the switch to lift/carry happens only after contact (gap about 4.7 cm, fingers stopped), so a condition of "stay in closing mode while the fingers are still closing" would never change training behaviour before contact. In the target it would hold the switch until contact.

This run identifies the switch. In training I compare layer-1 activations in closing mode (2–4 steps after the close command) and lift mode (9–12 steps after, past contact). I keep units with a large, consistent difference. Then I check two things:
- whether target seeds 0 and 18, at 7–11 steps after the close (fingers still moving), already sit in lift mode on those units;
- how strongly those units currently read finger velocity and gap.

The idea gains support if target failures are in lift mode while their gap is still about 6–6.6 cm, and if the switch units have little existing finger-input weight. That would explain why E1 can't hold them.

```python
_,_,h0dummy,_,_,_=policy_forward(W0o,tr['obs'][0][:2])
CM=[];LM=[];GC=[];GL=[]
for e in range(100):
    tc=first_close(tr,e); g=tr['phase_first_step'][e][1]
    if tc<0 or g<0 or g>tc+8: continue
    _,_,h0,_,_,_=policy_forward(W0o,tr['obs'][e][tc+2:tc+13])
    CM.append(h0[0:3].mean(0)); LM.append(h0[7:11].mean(0)); GC.append(gap(tr['obs'][e][tc+3])); GL.append(gap(tr['obs'][e][tc+9]))
CM=np.array(CM);LM=np.array(LM); D=LM-CM
cons=np.abs(D.mean(0))/(D.std(0)+1e-6)
top=np.argsort(-np.abs(D.mean(0))*np.minimum(cons,3))[:12]
print("train n",len(CM),"gap closing-mode med %.1f cm, lift-mode med %.1f cm"%(np.median(GC)*100,np.median(GL)*100))
print("top switch h0 units: unit, mean(lift-closing), consistency, |W0 finger-qpos|, |W0 finger-qvel| (normalized-input weights), |W0 joint_vel| max")
for u in top:
    print(f"  u{u:3d} d {D.mean(0)[u]:+.2f} cons {cons[u]:.1f} qpos {np.abs(W0o['W0'][u,60:62]).max():.2f} qvel {np.abs(W0o['W0'][u,62:64]).max():.2f} jvel {np.abs(W0o['W0'][u,35:42]).max():.2f} | W0 row norm {np.linalg.norm(W0o['W0'][u]):.2f}")
sw=top[:8]; dirv=np.sign(D.mean(0)[sw])
for s in [0,18,9,22,1,5,13]:
    e=tseeds.index(s); tc=first_close(tg,e); o=tg['obs'][e]
    _,_,h0,_,_,_=policy_forward(W0o,o[tc+1:tc+13])
    score=((h0[:,sw]-CM.mean(0)[sw])/(LM.mean(0)[sw]-CM.mean(0)[sw])).mean(1)   # 0=closing mode, 1=lift mode
    print(f"target seed {s} succ {int(tg['success'][e])}: lift-mode score steps 1..12 {np.round(score,1)} | gap {np.round(gap(o[tc+1:tc+13])*100,1)}")
```