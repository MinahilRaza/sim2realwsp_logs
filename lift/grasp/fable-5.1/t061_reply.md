HYPOTHESIS: Beyond the deadlock/asymmetry modes, the target's rigid contacts erode the success margin during the hold (cube hangs ≈1 cm below the grip site and slips ~5 mm more, eef held at ≈0.862 m); the hold height is anchored in a distributed way (configuration cues 0.22, eef_z 0.075, cube_z 0.04 mm/step per cm), so any single-cue shift buys only ~2–3 mm of hold height per cm of shift.

The lift-joint shift is no cleaner than the eef_z shift (j13 −1.5 cm: +5.4 mm for 1.0% approach flips vs eef_z −2 cm: +4.5 mm for 0.55%), so if I add a height edit at all it should be the eef_z shift, whose physical reading is simplest (the carried cube sits lower relative to the grip site than in training, so the policy should treat its grip site as lower). Whether its small side effects are acceptable depends on where the gripper-sign flips happen: flips just before the natural closing moment or during the recovery rise are harmless, flips during the hold (opening a holding gripper) or far from the cube during the approach are not. I now locate every a7 sign flip caused by the −2 cm and −3 cm shifts in all training and target episodes relative to the task phase (approach far/near, closing window, lift, hold, recovery) and measure how many hold steps turn from closing to opening. If hold-phase flips are rare (≪1% of hold steps) and approach flips cluster within a few steps of the natural closing time, I will save eef_z −2 cm as Edit C; otherwise I skip the height edit.

```python
def flip_phases(Wx,obs,acts,E):
    cnt={'approach_far':0,'approach_near':0,'close_win':0,'lift':0,'hold_pos2neg':0,'hold_neg2pos':0,'recovery':0}; tot={k:0 for k in cnt}
    for e in range(E):
        o=obs[e]; a0=policy_act(W,o); a1=policy_act(Wx,o); s=grasp_stats(obs,acts,e); tc=s['t_close']; fl=s['first_lift']
        d=np.linalg.norm(o[:,7:10],axis=1); lifted=o[:,2]>0.84
        for t in range(500):
            if t<tc-5: ph='approach_far' if d[t]>0.03 else 'approach_near'
            elif t<tc+5: ph='close_win'
            elif fl>=0 and t<fl+15: ph='lift'
            elif lifted[t]: ph='hold_pos2neg' if a0[t,7]>0 else 'hold_neg2pos'
            else: ph='recovery'
            tot[ph]+=1
            if np.sign(a0[t,7])!=np.sign(a1[t,7]): cnt[ph]+=1
    return cnt,tot
for nm,dz in [("eefz -2cm",-0.02),("eefz -3cm",-0.03)]:
    Wx=eefz_shift(W,dz)
    for lbl,obs,acts,E in [("TRAIN",otr,atr,100),("TARGET",otg,atg,20)]:
        cnt,tot=flip_phases(Wx,obs,acts,E)
        print(nm,lbl," ".join("%s %d/%d(%.2f%%)"%(k,cnt[k],tot[k],100*cnt[k]/max(tot[k],1)) for k in cnt))
# magnitude of a7 at flipped hold steps: are they near-zero chatter?
Wx=eefz_shift(W,-0.02); vals=[]
for e in range(100):
    o=otr[e]; a0=policy_act(W,o); a1=policy_act(Wx,o); m_=(np.sign(a0[:,7])!=np.sign(a1[:,7]))&(o[:,2]>0.84); vals+=list(np.abs(a0[m_,7]))
print("train hold flipped steps: n=%d, |a7_orig| median %.3f max %.3f"%(len(vals),np.median(vals) if vals else 0,max(vals) if vals else 0))
```