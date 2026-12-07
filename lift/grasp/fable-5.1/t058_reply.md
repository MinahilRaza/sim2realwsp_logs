HYPOTHESIS: Beyond the deadlock/asymmetry modes, the target's rigid contacts erode the success margin during the hold: the policy grasps high on the cube (grip site ≈9 mm above the cube centre at closing, so the cube hangs ≈1 cm below the grip site), the cube then slips a further ~5 mm, and the eef is held at only ≈0.862 m, so held cubes end within millimetres of the 0.84 threshold.

Joint-cue shifts are too invasive (lateral approach commands change 0.18–0.27 mm/step and recovery gripper flips reach 6–9%), so they are out; the eef_z-only shift is clean but weak (−3 cm → ≈+6.6 mm hold rise) and slightly raises the grasp point (+1.3 mm), which works against the margin. A different lever is the perceived cube height relative to the grip site (gripper_to_cube_z): perceiving the cube higher should make the policy descend deeper before closing (grasp lower on the cube, which also improves pad overlap) and lift a little more in the hold (+0.045 mm/step per cm measured), with a7 barely affected. I now test g2c_z shifts of +5/+10 mm, alone and combined with eef_z −3 cm, using the recorded descents as a proxy (where would the shifted policy first command closing, and at what eef height), the hold-phase implied rise, and approach/recovery disturbance. Confirmation: closing occurs a few mm lower with ≤1 step delay and <1% gripper flips elsewhere; refutation: closing time or lateral commands change substantially.

```python
def g2cz_shift(Wbase,dz):
    Wn=dict(Wbase); Wn['b0']=Wn['b0']+Wn['W0'][:,9]*(dz/std[9]); return Wn
print("g2c_z norm mean %.4f std %.4f"%(mean[9],std[9]))
base_close=np.mean([otr[e,tcl[e],47]-otr[e,tcl[e],2] for e in range(100) if tcl[e]>=0])
cands2={"g2cz +5mm":g2cz_shift(W,0.005),"g2cz +10mm":g2cz_shift(W,0.010),"g2cz +15mm":g2cz_shift(W,0.015),"eefz -3cm":eefz_shift(W,-0.03),"g2cz+10 & eefz-3":eefz_shift(g2cz_shift(W,0.010),-0.03)}
print("%-18s | t_close (88.2) | eef-cube z at close (%.4f) | implied hold rise mm | hold a7>0 (0.75) | approach mean|da| a7flip | lat|dcmd|@close | recovery mean|da| a7flip | descent dz cmd@tclose-1 (-1.750)"%base_close)
for nm,Wx in cands2.items():
    ts,_,_=first_close_t(Wx,otr); zc=np.mean([otr[e,ts[e],47]-otr[e,ts[e],2] for e in range(100) if ts[e]>=0])
    ah=policy_act(Wx,Hs); aa=policy_act(Wx,App); ar=policy_act(Wx,Rec); ad=policy_act(Wx,D2)
    print("%-18s | %.1f | %+.4f | %5.1f | %.2f | %.3f %.4f | %.3f | %.3f %.3f | %+.3f"%(nm,ts[ts>=0].mean(),zc,(deef(ah)[:,2].mean()-0.196)/G_tot*10,(ah[:,7]>0).mean(),np.abs(aa-a_app).mean(),(np.sign(aa[:,7])!=np.sign(a_app[:,7])).mean(),np.abs(deef(ad)[:,:2]-deef(policy_act(W,D2))[:,:2]).mean(),np.abs(ar-a_rec).mean(),(np.sign(ar[:,7])!=np.sign(a_rec[:,7])).mean(),deef(ad)[:,2].mean()))
# where does the descent stop? vertical command as a function of eef-cube dz in the recorded descent, base vs g2cz+10
Dsc=otr[:,70:100].reshape(-1,60); rel=Dsc[:,47]-Dsc[:,2]
for nm,Wx in [("base",W),("g2cz +10mm",cands2["g2cz +10mm"]),("g2cz +15mm",cands2["g2cz +15mm"])]:
    ad=policy_act(Wx,Dsc); dzc=deef(ad)[:,2]
    out=[]
    for lo,hi in [(0.03,0.04),(0.02,0.03),(0.01,0.02),(0.0,0.01),(-0.01,0.0)]:
        m_=(rel>=lo)&(rel<hi); out.append("rel %.2f..%.2f: dz %+.2f a7>0 %.2f (n=%d)"%(lo,hi,dzc[m_].mean(),(ad[m_,7]>0).mean(),m_.sum()))
    print(nm,"|"," | ".join(out))
```