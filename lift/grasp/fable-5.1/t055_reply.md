HYPOTHESIS: Beyond the deadlock/asymmetry modes, the target's rigid contacts erode the success margin during the hold: the cube hangs 1–2 cm below the grip site and keeps slipping slowly, while the policy's height regulation (weak, ≈0.1 mm/step per cm of perceived deficit) keeps the eef at ≈0.862 m, so held cubes end only a few mm above the 0.84 threshold.

The height test found a genuine, sign-consistent regulation pathway: perceiving the eef lower by 1/2 cm raises the hold-phase lift command by +0.075/+0.15 mm/step (cube_z: +0.04 per cm but it also lowers a7, which I do not want in the hold; g2c_z acts the other way and is used by the descent, so I leave it alone). Shifting only the eef_z reading disturbs the approach negligibly (mean|da| 0.010, gripper flips 0.2% at −1 cm). I now evaluate shifts of −1 to −3 cm on the eef_z column for: hold-phase lift command and a7 sign fraction (target and training holds), the end-of-descent vertical command and lateral commands in training approaches (the grip site must still reach the cube; fingers must not be driven into the table), and the recovery phases of ep0/ep8. I expect a roughly linear increase of the hold lift command with negligible change in approach descent depth; if the descent command changes by more than a fraction of a mm/step or gripper flips rise above ~1%, the shift is too large.

```python
def eefz_shift(Wbase,dz):
    Wn=dict(Wbase); Wn['b0']=Wn['b0']+Wn['W0'][:,47]*(dz/std[47]); return Wn
print("std eef_z %.4f cube_z %.4f; eef_z norm mean %.4f"%(std[47],std[2],mean[47]))
Hs=np.concatenate([otg[e,200:500] for e in succ_tg]); Htr=otr[:,200:500].reshape(-1,60)
App=otr[:,:100].reshape(-1,60); a_app=policy_act(W,App)
Desc=otr[:,75:95].reshape(-1,60); a_desc=policy_act(W,Desc)
Lift=np.concatenate([otr[e,100:140] for e in range(100)]); a_lift=policy_act(W,Lift)
Rec=np.concatenate([otg[0,150:200],otg[8,120:190]]); a_rec=policy_act(W,Rec)
for dz in [0,-0.01,-0.015,-0.02,-0.03]:
    Wx=eefz_shift(W,dz)
    ah=policy_act(Wx,Hs); atr_=policy_act(Wx,Htr); aa=policy_act(Wx,App); ad=policy_act(Wx,Desc); al=policy_act(Wx,Lift); ar=policy_act(Wx,Rec)
    print("shift %+.3f: TG hold dz %+.3f a7>0 %.2f | TR hold dz %+.3f a7>0 %.2f | approach mean|da| %.3f a7flip %.4f | descent dz cmd %+.3f (base %+.3f) lat|dcmd| %.3f | lift dz cmd %+.3f (base %+.3f) | recovery mean|da| %.3f a7flip %.3f"%(
        dz,deef(ah)[:,2].mean(),(ah[:,7]>0).mean(),deef(atr_)[:,2].mean(),(atr_[:,7]>0).mean(),np.abs(aa-a_app).mean(),(np.sign(aa[:,7])!=np.sign(a_app[:,7])).mean(),
        deef(ad)[:,2].mean(),deef(a_desc)[:,2].mean(),np.abs(deef(ad)[:,:2]-deef(a_desc)[:,:2]).mean(),deef(al)[:,2].mean(),deef(a_lift)[:,2].mean(),np.abs(ar-a_rec).mean(),(np.sign(ar[:,7])!=np.sign(a_rec[:,7])).mean()))
# where in the approach do actions change most for -2cm? per time step mean |da|
Wx=eefz_shift(W,-0.02); 
prof=[np.abs(policy_act(Wx,otr[:,t])-policy_act(W,otr[:,t])).mean() for t in range(0,500,10)]
print("mean|da| vs t (every 10 steps) for -2cm:",np.round(prof,3))
# descent depth check: eef z at t_close vs cube z: how does the policy's vertical command at the last descent steps depend on eef_z perception?
tcl=np.array([grasp_stats(otr,atr,e)['t_close'] for e in range(100)])
D2=np.array([otr[e,tcl[e]-1] for e in range(100) if tcl[e]>0]); 
for dz in [0,-0.02]:
    ad=policy_act(eefz_shift(W,dz),D2); print("at t_close-1: dz cmd %+.3f mm/step, a7 %.2f (shift %+.3f)"%(deef(ad)[:,2].mean(),ad[:,7].mean(),dz))
```