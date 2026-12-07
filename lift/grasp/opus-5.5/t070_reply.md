HYPOTHESIS: The target cube is about 3x heavier, so the policy's light-cube payload support falls short. Held cubes sag and slip lower, and marginal grasps stall pressing the cube on the table, which never happens in training. A gripper-closed payload feed-forward of the measured extra weight (Fix A) restores the training force balance on the cube.

The height sweep shows Fix A's one false-positive phase is harmless. In closed-empty states a7 hardly depends on arm height (it changes by ≤0.08 over -6 to +12 mm), and Fix A leaves a7 unchanged. It only adds about +1.6 mm/step of upward command, raising the hover by a few millimetres without affecting the deadlock or re-open decision. I will now record the session's findings in the notebook and build a quantitative comparison of candidate fixes on the phase sets, in both environments. The candidates are: Fix A (h191 gate, measured magnitude); Fix A2 (same feed-forward gated by the holding units 125/64); Fix A×2 (double magnitude, a sensitivity check); and Fix B (pitch-joint output rows scaled ×1.5, a fundamentally different "act more strongly everywhere" edit). For each I will report the approach disturbance, the vertical-command change in held, lift-off, stall and closed-empty states, the implied hold-height change (Δuz / 0.58), and any change to the gripper action. Fix A should change approach by about 0 and add +1.6 to +1.7 mm/step in every cube-in-gripper phase including stalls, with a7 untouched. If an alternative matches that with less side effect, I will switch.

```python
notes_add = """
## Session 2 findings (runs 41-69)
- Target success 17/20 vs matched train 20/20. Target failures ep6, ep15, ep16 all NEVER lifted; ep0/ep8 lost 100 reward via drops+regrasp; ep18 lifted only at t422.
- Grasp timing/height identical in matched pairs except ep6 (chaotic early close at t85: heavy cube doesn't tilt when brushed -> a7 sign flips).
- Post-lift drops (tg ep0@149, ep8@119) are sudden slip-outs at constant ez, full grip c=1 (grip relaxation refuted, run 48), no accel precursor (run 57).
- Drops concentrate on DIAGONAL grasps: |cube yaw - gripper yaw| (mod 90) at fall 33-44 deg vs 14-19 deg for non-falling holds (run 51). Policy never aligns wrist (corr(rel0,dj7)=0.03). Bad-outcome rate train: <=30deg ~3%, 30-38 30%, 38-46 58%; target 38-46: 80%.
- Wrist-yaw alignment fix REJECTED: policy holds q7 with stiff loop (q7 sd 1.2 deg; +-10 deg rotation saturates a6 and changes arm |da| 0.56-0.70, a7 0.45-0.85) (run 54).
- Closed-empty deadlock (tg15): a7 stays + for any finger width (run 62) -> width-gated reopen would not work. Rejected.
- STALLS (closed on cube, cz<0.832, >=40 steps): train 0/100 eps, target 3/20 (ep6 339 st, ep16 369, ep18 262) (run 63). In training twins the same marginal grasps chatter and the light cube creeps up; heavy cube stays -> static fixed point uz -4.5/-8 mm/step (run 64). Holding units h1[125]/h1[64] half-on in stalls; input attribution diffuse (run 66) -> no clean detector edit.
- Hold: target cz_end 0.8578 vs 0.8635 (deficit 5.7mm = 1.8 sag + 2.6 lower at liftoff + faster creep 3.6 vs 1.6 mm/400). Policy blind to in-grip slip: slope drop +0.58 mm/step per mm, slip ~0 (cz +0.074 cancels g2c -0.068) (run 60); spread over many units (run 61).
- Payload estimate robust: held uz train 0.91, target 2.52 mm/step (ratio 2.8); dff bootstrap tight; unmatched estimate 1.61 vs dff 1.70 (run 68).
- Gate h191 = (h+1)/2: 0.99 liftoff, 0.95 stalls, 0.99 held, 0.00 reach, 0.99 closed-empty (harmless: a7 unchanged, run 69). h125/h64 poor gates in stalls (0.58/0.25).
"""
with open('/work/notes.md','a') as f: f.write(notes_add)
def make_fixA2(Wd,dff_):
    W=dict((k,v.copy()) for k,v in Wd.items()); W['W2'][:,125]+=dff_/4; W['W2'][:,64]-=dff_/4; W['b2']+=dff_/2; return W
cands={'FixA':WA,'FixA2(hold gate)':make_fixA2(Wor,dff),'FixA x2':make_fixA(Wor,2*dff),'FixB k1.5':make_fixB(Wor,1.5)}
apr={'train':np.concatenate([Otr[i,10:80:2] for i in range(100)]),'target':np.concatenate([Otg[i,10:80:2] for i in range(20)])}
ph={'liftoff':ref,'stall(tg)':stall_S,'held tr':PS['held train'],'held tg':PS['held target'],'closed-empty':PS['closed empty']}
print("cand              | approach |da|arm tr/tg  | duz mm/step: liftoff stall held_tr held_tg c-empty | hold dh(mm) | max|da7|")
for nm,W in cands.items():
    s=f"{nm:17s} |"
    s+=" ".join(f"{np.abs(policy_act(W,S)[:,:7]-policy_act(Wor,S)[:,:7]).mean():.4f}" for S in apr.values())+"   |"
    d7=[]
    for k_,S in ph.items():
        a1=policy_act(W,S); a0=policy_act(Wor,S); s+=f" {(uz(a1)-uz(a0)).mean()*1e3:+5.2f}"; d7.append(np.abs(a1[:,7]-a0[:,7]).max())
    s+=f" | {(uz(policy_act(W,ph['held tg']))-uz(policy_act(Wor,ph['held tg']))).mean()*1e3/0.58:+.1f} | {max(d7):.3f}"
    print(s)
```