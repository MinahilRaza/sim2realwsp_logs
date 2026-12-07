HYPOTHESIS: The target's rigid contacts break the sloppy learned grasps (pop-outs, wedges, deadlocks, slow slip); the edits unfreeze the deadlock states (the original policy commands ≈0 motion there) with movement mostly toward the cube and upward, though a full regrasp of a side-lying cube remains uncertain.

With the metric fixed, the picture is consistent: in all side-lying deadlocks the original policy outputs essentially no motion (predicted lateral 0.03 mm/step, dz ≈0), while the edited policy produces 0.3–1.1 mm/step of lateral motion directed toward the cube in tr89/tr84/tg15/tr22 (sideways in tr57/tr86) plus a rise, and opens the gripper in tg15/tr84 — a partial but real unfreezing, with the linear eef model validated on normal approach states (+0.8 mm/step toward the cube, matching behaviour). I will now produce the final per-episode validation table for the saved edit (A'+B+C) on the 20 target and the 9 failing training episodes, plus the per-phase change statistics in both environments, record the predicted outcome per failure mode in the notes, and make sure /work/edited and /work/best_4 agree. This closes the diagnostic loop; unless the table shows an unexpected change in a clean episode, the current edit is my submission candidate.

```python
W=current_weights()
for lbl,obs,acts,E in [("TRAIN",otr,atr,100),("TARGET",otg,atg,20)]:
    agg={}
    for e in range(E):
        o=obs[e]; a0=policy_act(Worig,o); a1=policy_act(W,o); d=np.abs(a1-a0); ph=phase_labels(obs,acts,e)
        for p in ['approach','closing','lift','hold','stuck/recovery']:
            m_=ph==p
            if m_.sum()==0: continue
            A=agg.setdefault(p,[0,0,0,0,0.0]); A[0]+=m_.sum(); A[1]+=(d[m_].max(1)>0.1).sum(); A[2]+=(d[m_].max(1)>0.3).sum(); A[3]+=(np.sign(a0[m_,7])!=np.sign(a1[m_,7])).sum(); A[4]+=d[m_,:7].sum()
    print(lbl," | ".join("%s: n=%d >0.1 %.1f%% >0.3 %.1f%% a7flip %.1f%% |da_arm| %.3f"%(p,A[0],100*A[1]/A[0],100*A[2]/A[0],100*A[3]/A[0],A[4]/A[0]/7) for p,A in agg.items()))
print("\nTARGET per episode (A'+B+C vs orig)")
for e in range(20):
    o=otg[e]; a0=policy_act(Worig,o); a1=policy_act(W,o); d=np.abs(a1-a0).max(1); ch=np.where(d>0.3)[0]
    hold=o[:,2]>0.84
    print("ep%2d succ %d final z %.3f: >0.3 in %3d steps%s | hold a7>0 orig %.2f new %.2f"%(e,o[-1,2]>0.84,o[-1,2],len(ch)," (t%d-%d) dz %+.2f->%+.2f a7 %+.2f->%+.2f"%(ch[0],ch[-1],deef(a0[ch])[:,2].mean(),deef(a1[ch])[:,2].mean(),a0[ch,7].mean(),a1[ch,7].mean()) if len(ch) else "",(a0[hold,7]>0).mean() if hold.any() else np.nan,(a1[hold,7]>0).mean() if hold.any() else np.nan))
print("\nTRAIN failures")
for e in np.where(~tr['success'])[0]:
    o=otr[e]; a0=policy_act(Worig,o); a1=policy_act(W,o); d=np.abs(a1-a0).max(1); ch=np.where(d>0.3)[0]
    tw,dl,_=toward_cmd(W,o[ch]) if len(ch) else (np.array([0]),np.zeros((1,3)),None)
    print("ep%2d: >0.3 in %3d steps%s"%(e,len(ch)," (t%d-%d) dz %+.2f->%+.2f toward %+.2f a7 %+.2f->%+.2f"%(ch[0],ch[-1],deef(a0[ch])[:,2].mean(),dl[:,2].mean(),tw.mean(),a0[ch,7].mean(),a1[ch,7].mean()) if len(ch) else ""))
import filecmp; print("edited == best_4:",all(filecmp.cmp('/work/edited/'+f,'/work/best_4/'+f,shallow=False) for f in os.listdir('/work/edited')), os.listdir('/work/edited'))
```