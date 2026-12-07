HYPOTHESIS: Beyond the deadlock/asymmetry modes, the target's rigid contacts erode the success margin during the hold: the policy grasps high on the cube (grip site ≈9 mm above the cube centre at closing), the cube hangs ≈1 cm below the grip site and slips a further ~5 mm, and the eef is held at only ≈0.862 m, so held cubes end within millimetres of the 0.84 threshold.

The last block failed on a formatting bug (a stray `%-18s` in the header line), so no new evidence yet. I rerun the same test: g2c_z shifts of +5/+10/+15 mm (perceiving the cube higher relative to the grip site), alone and combined with eef_z −3 cm, checking on the recorded descents where the shifted policy would first command closing and at what grip-site height relative to the cube, the implied hold-phase rise, gripper-sign flips in approach/recovery, and the vertical command as a function of the grip-to-cube height difference during the descent. Confirmation would be a lower closing height (a few mm) with ≤1 step delay and <1% gripper flips elsewhere.

```python
header="%-18s | t_close (88.2) | eef-cube z at close (base %+.4f) | implied hold rise mm | hold a7>0 (0.75) | approach mean|da| a7flip | lat|dcmd|@close | recovery mean|da| a7flip | descent dz cmd@tclose-1 (-1.750)"%("variant",base_close)
print(header)
for nm,Wx in cands2.items():
    ts,_,_=first_close_t(Wx,otr); zc=np.mean([otr[e,ts[e],47]-otr[e,ts[e],2] for e in range(100) if ts[e]>=0])
    ah=policy_act(Wx,Hs); aa=policy_act(Wx,App); ar=policy_act(Wx,Rec); ad=policy_act(Wx,D2)
    print("%-18s | %.1f | %+.4f | %5.1f | %.2f | %.3f %.4f | %.3f | %.3f %.3f | %+.3f"%(nm,ts[ts>=0].mean(),zc,(deef(ah)[:,2].mean()-0.196)/G_tot*10,(ah[:,7]>0).mean(),np.abs(aa-a_app).mean(),(np.sign(aa[:,7])!=np.sign(a_app[:,7])).mean(),np.abs(deef(ad)[:,:2]-deef(policy_act(W,D2))[:,:2]).mean(),np.abs(ar-a_rec).mean(),(np.sign(ar[:,7])!=np.sign(a_rec[:,7])).mean(),deef(ad)[:,2].mean()))
Dsc=otr[:,70:100].reshape(-1,60); rel=Dsc[:,47]-Dsc[:,2]
for nm,Wx in [("base",W),("g2cz +10mm",cands2["g2cz +10mm"]),("g2cz +15mm",cands2["g2cz +15mm"])]:
    ad=policy_act(Wx,Dsc); dzc=deef(ad)[:,2]
    out=[]
    for lo,hi in [(0.03,0.04),(0.02,0.03),(0.01,0.02),(0.0,0.01),(-0.01,0.0)]:
        m_=(rel>=lo)&(rel<hi); out.append("rel %.2f..%.2f: dz %+.2f a7>0 %.2f (n=%d)"%(lo,hi,dzc[m_].mean(),(ad[m_,7]>0).mean(),m_.sum()))
    print(nm,"|"," | ".join(out))
```