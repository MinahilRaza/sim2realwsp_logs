HYPOTHESIS: Beyond the deadlock/asymmetry modes, the target's rigid contacts erode the success margin during the hold: fingers stop at the cube surface near its top so the cube hangs 1–2 cm below the grip site and keeps slipping down slowly (−0.016→−0.021 m in ep1 over 380 steps), while the policy regulates the eef to only ≈0.862 m, leaving two of 17 successful target episodes within 4 mm of the 0.84 threshold (training minimum margin 10 mm).

The hold-phase comparison shows that in the target the cube sags relative to the eef over time and the eef itself is held ~4 mm lower than in training (0.8616 vs 0.8651), producing end heights of 0.843–0.844 in ep1/ep2, so unseen episodes with slightly more slip will fail while still holding the cube. A principled remedy is to make the policy hold higher by changing what it reads as height, but only if the hold height is regulated through an input I can shift (eef_pos z, cube_pos z) rather than through joint angles. I now test on the target hold states (t=200–500, successful episodes) whether perceiving the eef and/or cube 1 cm lower produces an upward command (predicted dz > 0 via the linear eef model) and perceiving them higher produces a downward one, and I measure how much the same shift alters approach-phase actions on training data (t<100), where the absolute heights also enter. A clear, sign-consistent height response in the hold with negligible approach disturbance would make a 1 cm perceptual height shift a candidate Edit C; no response would mean the height is regulated through joint angles and this lever is closed.

```python
succ_tg=[e for e in range(20) if otg[e,-1,2]>0.84]
H=np.concatenate([otg[e,200:500] for e in succ_tg]); a_h=policy_act(W,H); base_dz=deef(a_h)[:,2]
def shift_obs(o,cols,d):
    p=o.copy(); 
    for c in cols: p[...,c]+=d
    return p
print("hold states n=%d, base pred dz %.3f mm/step, actual eef drift over hold ~0"%(len(H),base_dz.mean()))
for nm,cols in [("eef_z only",[47]),("cube_z only",[2]),("eef_z+cube_z",[2,47]),("g2c_z only",[9])]:
    for d in [-0.02,-0.01,0.01,0.02]:
        a1=policy_act(W,shift_obs(H,cols,d)); dz=deef(a1)[:,2]
        print("  %-13s %+.2f m: pred dz %+.3f mm/step (a7 %.2f->%.2f, mean|da arm| %.3f)"%(nm,d,dz.mean(),a_h[:,7].mean(),a1[:,7].mean(),np.abs(a1[:,:7]-a_h[:,:7]).mean()))
# training hold: same test to see if the response is a learned regulation
Htr=otr[:,200:500].reshape(-1,60); a_tr=policy_act(W,Htr)
for d in [-0.01,0.01]:
    a1=policy_act(W,shift_obs(Htr,[2,47],d)); print("train hold eef+cube z %+.2f: pred dz %+.3f (base %+.3f)"%(d,deef(a1)[:,2].mean(),deef(a_tr)[:,2].mean()))
# how does hold height relate to anything? regress eef_z at t=300 on eef_z at t=150, cube init pos etc (train)
ez=otr[:,300,47]; print("train eef z t=300 mean %.4f std %.4f ; corr with cube size proxy (sep at hold) %.2f"%(ez.mean(),ez.std(),np.corrcoef(ez,otr[:,300,56]-otr[:,300,57])[0,1]))
# approach-phase disturbance of the shift (train t<100)
App=otr[:,:100].reshape(-1,60); a_app=policy_act(W,App)
for nm,cols in [("eef_z",[47]),("cube_z",[2]),("eef_z+cube_z",[2,47])]:
    a1=policy_act(W,shift_obs(App,cols,-0.01)); d=np.abs(a1-a_app)
    print("approach shift %-12s -1cm: mean|da| %.3f, frac any>0.3 %.3f, a7 flips %.4f"%(nm,d.mean(),(d.max(1)>0.3).mean(),(np.sign(a1[:,7])!=np.sign(a_app[:,7])).mean()))
```