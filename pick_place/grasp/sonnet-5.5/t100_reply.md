HYPOTHESIS: The target gripper's integrated command runs about 3x slower, but the policy times its gripper commands for the fast training gripper. In training it pre-closes the fingers during the approach with brief close pulses (median gap 7.9 → 6.6 cm by the sustained close), so contact follows about 5 steps later. In the target the same pulses barely move the fingers (gap still 7.95 cm at the sustained close), contact takes about 14 steps, and the policy lifts and carries with the fingers still open, tipping the carton. On release the analogous 13-step lag makes it let go too late along the -x sweep.

Run 98 is the strongest closing evidence so far. Training's median gap falls steadily over the last 15 steps of the approach, from 7.93 to 6.62 cm at the first sustained close command (10th percentile 5.5 cm). The target's stays at 7.95 cm. Training a7 also crosses zero in 8% of reach steps, against 0% in the target, because in training the fingers' visible motion feeds back into further closing.

So the policy's ~6-step "close-then-lift" timing assumes fingers that are already partly closed. The cause-level fix is to anticipate: start closing earlier in the approach, so the target arrives at the sustained close with a training-like gap.

The margins look workable. Target reach-phase z7 has 99th percentile -0.09, and post-release z7 near the carton (with the current edit) has 99th percentile -0.18, so a positive a7 bias has some room before it causes premature or repeat closes.

This run evaluates uniform close-bias candidates δ ∈ {0.25, 0.5, 0.75} on top of candidate 1. Spatial matching is the robustness criterion. In training, I find where sustained finger closing starts: hand-to-carton distance and hand height relative to the carton. In the target, I find where the biased policy would start sustained closing: three positive a7 steps in a row, which is exact on recorded observations until the fingers move.

A good δ makes the target onset distance overlap training's, with no onsets far beyond training's range (too-early closing) and no sustained closes after release. Too small a δ leaves the target lagging; too large closes before the hand straddles the carton.

```python
def onset_sustained(z, t_lo, t_hi, n=3):
    for t in range(t_lo, t_hi):
        if np.all(z[t:t+n]>0): return t
    return -1
# training: onset of finger closing (gap starts falling) relative geometry
TD=[]
for e in range(100):
    o=tr['obs'][e]; tc=first_close(tr,e)
    if tc<30: continue
    g_=gap(o); ts=np.where(g_[tc-30:tc+1] < 7.80e-2)[0]
    t_on = tc-30+ts[0] if len(ts) else tc
    d3=o[t_on,7:10]-o[t_on,49:52]
    TD.append((np.linalg.norm(d3), d3[2], tc-t_on))
TD=np.array(TD)
print("TRAIN finger-closing onset: dist hand-carton p10/50/90",np.round(np.percentile(TD[:,0],[10,50,90])*100,1),"cm | carton-z minus hand-z",np.round(np.percentile(TD[:,1],[10,50,90])*100,1),"cm | lead before sustained close",np.percentile(TD[:,2],[10,50,90]))
for delta in [0.0,0.25,0.5,0.75]:
    R=[]; early_reach=0; post_sust=0
    for e in range(20):
        o=tg['obs'][e]; tc=first_close(tg,e)
        if tc<30: continue
        _,_,_,_,h1,_=policy_forward(WC,o); z7=h1@WC['W2'][7]+WC['b2'][7]+delta
        t_on=onset_sustained(z7, 5, tc+1)
        if t_on<0: t_on=tc
        d3=o[t_on,7:10]-o[t_on,49:52]
        R.append((tc-t_on, np.linalg.norm(d3), d3[2]))
        if t_on < tc-25: early_reach+=1
        a,ph=tg['actions'][e],tg['phases'][e]; t0=open_cmd(o,a,ph)
        if t0>0:
            tf=finger_open_step(o,t0)
            if tf>0 and onset_sustained(z7, tf+5, 495, n=6)>0: post_sust+=1
    R=np.array(R)
    print(f"delta={delta:.2f} TARGET n={len(R)} lead vs orig close p10/50/90 {np.percentile(R[:,0],[10,50,90])} | onset dist p10/50/90 {np.round(np.percentile(R[:,1],[10,50,90])*100,1)} cm | dz {np.round(np.percentile(R[:,2],[10,50,90])*100,1)} | onsets >25 steps early {early_reach} | post-release 6-step closes {post_sust}")
```