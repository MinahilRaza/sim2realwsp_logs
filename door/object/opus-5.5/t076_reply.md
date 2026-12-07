HYPOTHESIS: The target handle has a return spring (with stiction) that the training handle lacks, so the lever no longer props the fingers open during turning and pulling. The policy's gripper loop closes them, and its finger-width-gated turning and pulling drives collapse. Candidate 1 (A248, δ 0.6) restores open fingers in those phases through the policy's own "handle engaged" unit.

The comparison table favours A. A248 at δ 0.6 raises the target turning drive from 0.30 to 0.93 and the pull drive from 0.36 to 1.25, and makes actions more training-like (cosine 0.60 / 0.57). In training it leaves approach, engagement and turning at their baseline action differences (0.036 / 0.092 / 0.108). It changes only pull and hold-open actions, by 0.16 and 0.15 respectively, always toward pushing the door open.

The two alternatives are worse:
- **B (arm feedforward):** comparable target drive at κ 1.0 (1.22 / 1.35), but it disturbs training engagement, turning, pull and hold much more (0.125 / 0.177 / 0.234 / 0.375), and it pushes blindly when the gripper is off the lever.
- **C (global gripper bias):** weaker in the target (0.63 / 0.77) and doubles the approach-phase change.

Before finalising I will run a per-episode robustness check of the saved edit across all 100 training and 20 target episodes. Approach-phase gripper command signs should be unchanged in every episode. The gate unit should be off before contact in every episode. Every target episode's turn and pull states should be driven toward opening the fingers. A single episode where the gate fires during free-space approach, or fails to fire during turning, would argue for a different gate or strength.

```python
Wcur=current_weights()
_,_,_,_,h1all,outall = policy_forward(Wcur, otr.reshape(-1,64)); h1all=h1all.reshape(100,500,256); outall=outall.reshape(100,500,8)
o0=policy_forward(W0, otr.reshape(-1,64))[5].reshape(100,500,8)
ap_flip=[]; gate_pre=[]
for e in range(100):
    m_=lab_tr[e]=='approach'; ap_flip.append((np.sign(outall[e,m_,7])!=np.sign(o0[e,m_,7])).mean() if m_.any() else 0)
    pre = (otr[e,:,hq][:,0]<0.005)&(np.linalg.norm(otr[e,:,S('handle_to_eef_pos')],axis=-1)>0.06); gate_pre.append(h1all[e,pre,248].max() if pre.any() else -1)
ap_flip=np.array(ap_flip); gate_pre=np.array(gate_pre)
print('TRAIN approach gripper sign flips per ep: max', ap_flip.max().round(3), ' eps>2%:', int((ap_flip>0.02).sum()), ' | max h1[248] pre-contact per ep: max', gate_pre.max().round(2), ' median', np.median(gate_pre).round(2))
tg_open_frac=[]
for e in range(20):
    m_=(lab_tg[e]=='turn')|(lab_tg[e]=='pull')
    X=otg[e][m_]
    tg_open_frac.append((grip_sign_at(Wcur,X,0.02)<0).mean() if len(X) else np.nan)
print('TARGET per-ep frac turn/pull states with opening cmd at f=0.02:', np.round(tg_open_frac,2))
open('/work/notes.md','a').write("""
## Comparison (run 75), closed-loop finger model; TRAIN |da| vs recorded (orig baseline appr .036 eng .095 turn .111 pull .047 open .072)
- A248 d0.6: TG turn drive .93 cos .60, TG pull 1.25 cos .57; TRAIN appr .036 eng .092 turn .108 pull .157 open .148
- A248 d0.4: TG .80/.50, 1.10/.55; TRAIN pull .138 open .071
- B248 k1.0 (arm feedforward): TG 1.22/.59, 1.35/.80; TRAIN eng .125 turn .177 pull .234 open .375 (+ blind push when gripper off lever)
- C bias -0.4: TG .63/.40, .77/.45; TRAIN appr .070
=> SAVED candidate 1 = A248 d0.6 (W2[7,248] -= 0.6; b2[7] -= 0.596), copy in /work/best_1. Code runs 66,67,74 (H1 from run 66 seed 2).
""")
```