HYPOTHESIS: The target gripper's integrated command runs about 3x slower. On release, cartons are let go about 13 steps late along the -x sweep. On closing, the fingers take about 14 steps instead of about 6, and the finger-speed-keyed closing behaviour is under-driven, so the hand moves before two-pad contact and tips the carton.

Candidate 1 (E1 with k=2.5 plus R235 with c=1.25) is saved, and a backup is in /work/best_1. Run 94's change map is less clean than I wanted:
- Target pre-close and carry arm changes are small (0.037), and closing changes are large as intended (0.174).
- But a7 changes sign in 8.6% of target carry steps.
- It changes sign in 31–43% of post-release steps in both environments.
- In the training environment it changes sign in 4.8% of pre-close steps (E1 seeing training's fast fingers 2.5x too fast).

Not every flip is a problem. A flip toward open after release, or for seeds 4 and 17 over the compartment, is intended or harmless. A flip toward close after release, or toward open mid-carry outside the compartment, would be a real failure risk.

This run splits the flips by direction, episode, and carton position:
- target carry flips: which episodes, and carton x,y;
- post-release flips: open→close vs close→open;
- training pre-close flips: whether they would make the gripper close early in the training environment.

Candidate 1 stays if the target carry flips are toward open and occur only over the compartment (seeds 4 and 17), and post-release flips are toward open. Close-direction flips near the carton would refute it.

```python
def flips_detail(d,e,W):
    o,a,ph=d['obs'][e],d['actions'][e],d['phases'][e]
    aO=policy_act(W0o,o); aN=policy_act(W,o)
    return o,aO[:,7],aN[:,7]
print("TARGET carry-window flips:")
for e,s in enumerate(tseeds):
    o,a,ph=tg['obs'][e],tg['actions'][e],tg['phases'][e]; t0=open_cmd(o,a,ph); g=tg['phase_first_step'][e][1]
    if t0<0 or g<0: continue
    o,aO,aN=flips_detail(tg,e,WC); ts=np.arange(g+10,max(t0-15,g+10))
    fl=ts[np.sign(aN[ts])!=np.sign(aO[ts])]
    if len(fl): print(f"  seed {s}: {len(fl)} flips, to-open {np.sum(aN[fl]<0)}, carton y range {o[fl,8].min():+.3f}..{o[fl,8].max():+.3f} x {o[fl,7].min():+.3f}..{o[fl,7].max():+.3f}")
for nm,d,eps in [('TRAIN',tr,range(100)),('TARGET',tg,range(20))]:
    to_open=0; to_close=0; close_near=0; pre_to_close=0; pre_to_open=0; pre_ts=[]
    for e in eps:
        o,aO,aN=flips_detail(d,e,WC); a,ph=d['actions'][e],d['phases'][e]
        t0=open_cmd(o,a,ph); tf=finger_open_step(o,t0) if t0>0 else -1; tc=first_close(d,e)
        if tf>0:
            ts=np.arange(tf+5,500); fl=ts[np.sign(aN[ts])!=np.sign(aO[ts])]
            to_open+=np.sum(aN[fl]<0); cl=fl[aN[fl]>0]; to_close+=len(cl)
            dist=np.linalg.norm(o[cl,7:10]-o[cl,49:52],axis=1); close_near+=np.sum(dist<0.06)
        if tc>0:
            ts=np.arange(0,tc); fl=ts[np.sign(aN[ts])!=np.sign(aO[ts])]
            pre_to_close+=np.sum(aN[fl]>0); pre_to_open+=np.sum(aN[fl]<0); pre_ts+=list(fl)
    print(f"{nm}: post-release flips to-open {to_open}, to-close {to_close} (of which hand<6cm from carton {close_near}) | pre-close flips to-close {pre_to_close}, to-open {pre_to_open}, steps p10/50/90 {np.percentile(pre_ts,[10,50,90]) if pre_ts else '-'}")
```