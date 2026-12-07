HYPOTHESIS: Beyond the deadlock/asymmetry modes, the target's rigid contacts erode the success margin during the hold (cube hangs ≈1 cm below the grip site, slips ~5 mm more, eef held at ≈0.862 m); the descent/closing height is set by the arm configuration cues, not by the grip-to-cube height reading.

The g2c_z shift is a dead lever: the vertical command versus actual grip-to-cube height is unchanged under ±10–15 mm shifts (the descent stops at the same height) and the closing fraction even rises slightly, so the policy terminates the descent from arm-configuration cues. That leaves two ways to hold higher: the eef_z reading (clean, −2/−3 cm → +4.4/+6.6 mm) or a configuration-cue shift restricted to the lift joints (shoulder joint 1 and elbow joint 3, which carry the vertical motion: dq/dz = −2.24 and −0.79 rad/m), avoiding joints 0/2/4/6 whose shifts drove the large lateral disturbance seen before. I test joint{1,3}-only virtual-lower-arm shifts of −1/−1.5/−2 cm, alone and with eef_z −2 cm, on the same battery (implied hold rise, approach/recovery gripper flips, lateral command change at closing, closing height). I will adopt the variant that yields ≥6 mm implied rise with approach flips <1% and lateral disturbance <0.05 mm/step; if none qualifies I will keep only eef_z −2 cm or skip Edit C.

```python
def joint_shift(Wbase,joints,dh):
    Wn=dict(Wbase); W0_=Wn['W0']; b=Wn['b0'].copy()
    for j in joints:
        dq_=Jz[j]*dh; q=qhold[j]
        b+= W0_[:,10+j]*(dq_/std[10+j]) + W0_[:,17+j]*((-np.sin(q)*dq_)/std[17+j]) + W0_[:,24+j]*((np.cos(q)*dq_)/std[24+j])
    Wn['b0']=b; return Wn
cands3={"eefz -2cm":eefz_shift(W,-0.02),"j13 -1cm":joint_shift(W,[1,3],-0.01),"j13 -1.5cm":joint_shift(W,[1,3],-0.015),"j13 -2cm":joint_shift(W,[1,3],-0.02),"j1 -1.5cm":joint_shift(W,[1],-0.015),"j13 -1cm & eefz -2":eefz_shift(joint_shift(W,[1,3],-0.01),-0.02)}
print("%-20s | t_close | eef-cube z@close (+0.0080) | implied rise mm | hold a7>0 | appr mean|da| a7flip | lat|dcmd|@close | lift dz (0.638) | recov mean|da| a7flip"%"variant")
for nm,Wx in cands3.items():
    ts,_,_=first_close_t(Wx,otr); zc=np.mean([otr[e,ts[e],47]-otr[e,ts[e],2] for e in range(100) if ts[e]>=0])
    ah=policy_act(Wx,Hs); aa=policy_act(Wx,App); ar=policy_act(Wx,Rec); ad=policy_act(Wx,D2); al=policy_act(Wx,Lift)
    print("%-20s | %.1f | %+.4f | %5.1f | %.2f | %.3f %.4f | %.3f | %+.3f | %.3f %.3f"%(nm,ts[ts>=0].mean(),zc,(deef(ah)[:,2].mean()-0.196)/G_tot*10,(ah[:,7]>0).mean(),np.abs(aa-a_app).mean(),(np.sign(aa[:,7])!=np.sign(a_app[:,7])).mean(),np.abs(deef(ad)[:,:2]-deef(policy_act(W,D2))[:,:2]).mean(),deef(al)[:,2].mean(),np.abs(ar-a_rec).mean(),(np.sign(ar[:,7])!=np.sign(a_rec[:,7])).mean()))
# check consistency of the joint-based model: in hold states, does virtual raise via joints 1,3 only reproduce most of the joints-only gain?
for dh in [-0.01]:
    p=Hs.copy()
    for j in [1,3]:
        p[:,10+j]+=Jz[j]*dh; p[:,17+j]=np.cos(p[:,10+j]); p[:,24+j]=np.sin(p[:,10+j])
    a1=policy_act(W,p); print("hold: joints{1,3} virtual raise -1cm gain %.3f per cm (all joints 0.22, total 0.33)"%((deef(a1)[:,2].mean()-0.196)/(dh*100)))
```