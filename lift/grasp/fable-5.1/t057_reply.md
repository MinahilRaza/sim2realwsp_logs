HYPOTHESIS: Beyond the deadlock/asymmetry modes, the target's rigid contacts erode the success margin during the hold (cube hangs 1–2 cm lower in the grip, eef held at ≈0.862 m); the policy's hold height is regulated mostly through joint-angle cues (0.22 of the total 0.33 mm/step per cm) with eef_z contributing 0.075 and cube_z 0.04.

The total restoring gain is 0.33 mm/step per cm, so an eef_z-only shift yields only ~23% of its nominal value (−3 cm → ≈+7 mm hold rise), while a consistent "virtual lower arm" shift through the joint cues would move the equilibrium almost one-for-one — but joint cues also shape the approach, so I must check how much a joint-cue shift (Jz·δ on joint positions with linearised cos/sin) disturbs approach, descent depth, lateral commands and recovery, and whether larger eef_z shifts (−4/−5 cm) stay linear and harmless. I will compare three variants: eef_z −3/−4/−5 cm, joints-only −1/−1.5 cm, and joints+eef_z −1 cm, reporting hold-gain-implied rise (Δcmd/G_tot), approach a7 flips, end-of-descent vertical command, and recovery disturbance. A variant giving ≥1 cm implied rise with <1% gripper flips and <0.05 mm/step descent change would be acceptable as Edit C; otherwise I settle for the modest eef_z shift or none.

```python
qhold=Hs[:,10:17].mean(0)
def virtual_shift(Wbase,dh_j,dh_e):
    Wn=dict(Wbase); W0_=Wn['W0']; b=Wn['b0'].copy()
    if dh_j!=0:
        dq_=Jz*dh_j
        b+= (W0_[:,10:17]*(dq_/std[10:17])).sum(1)
        b+= (W0_[:,17:24]*((-np.sin(qhold)*dq_)/std[17:24])).sum(1)
        b+= (W0_[:,24:31]*((np.cos(qhold)*dq_)/std[24:31])).sum(1)
    if dh_e!=0: b+= W0_[:,47]*(dh_e/std[47])
    Wn['b0']=b; return Wn
print("joint stds:",np.round(std[10:17],3)," Jz*1cm:",np.round(Jz*0.01,4))
G_tot=0.33
cands={"eefz -3cm":(0,-0.03),"eefz -4cm":(0,-0.04),"eefz -5cm":(0,-0.05),"joints -1cm":(-0.01,0),"joints -1.5cm":(-0.015,0),"joints+eefz -1cm":(-0.01,-0.01),"joints+eefz -1.5cm":(-0.015,-0.015)}
print("%-20s | implied rise(mm) TG/TR | hold a7>0 | approach mean|da| a7flip | descent dz@tclose-1 (base -1.750) lat|dcmd| | lift dz (base 0.638) | recovery mean|da| a7flip"%"variant")
for nm,(dj,de) in cands.items():
    Wx=virtual_shift(W,dj,de)
    ah=policy_act(Wx,Hs); at_=policy_act(Wx,Htr); aa=policy_act(Wx,App); ad=policy_act(Wx,D2); al=policy_act(Wx,Lift); ar=policy_act(Wx,Rec)
    rise_tg=(deef(ah)[:,2].mean()-0.196)/G_tot*10; rise_tr=(deef(at_)[:,2].mean()-0.098)/0.39*10
    print("%-20s | %5.1f / %5.1f | %.2f | %.3f %.4f | %+.3f %.3f | %+.3f | %.3f %.3f"%(nm,rise_tg,rise_tr,(ah[:,7]>0).mean(),np.abs(aa-a_app).mean(),(np.sign(aa[:,7])!=np.sign(a_app[:,7])).mean(),deef(ad)[:,2].mean(),np.abs(deef(ad)[:,:2]-deef(policy_act(W,D2))[:,:2]).mean(),deef(al)[:,2].mean(),np.abs(ar-a_rec).mean(),(np.sign(ar[:,7])!=np.sign(a_rec[:,7])).mean()))
# closing time check for joints variants (train)
for nm in ["joints -1cm","joints+eefz -1cm","eefz -4cm"]:
    ts,dx,dy=first_close_t(virtual_shift(W,*cands[nm]),otr); print("%s: t_close mean %.1f (base 88.2), eef z at close %.4f (base %.4f)"%(nm,ts[ts>=0].mean(),np.mean([otr[e,ts[e],47] for e in range(100) if ts[e]>=0]),np.mean([otr[e,tcl[e],47] for e in range(100) if tcl[e]>=0])))
```