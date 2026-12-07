HYPOTHESIS: Rigid contacts in the target make the learned grasp geometry fail (closing with ~11 mm offset at arbitrary yaw): corner/off-centre grasps slip or wedge, and the resulting asymmetric finger states and side-lying cube poses are out-of-distribution inputs in which the network stops lifting or freezes.

The last run settled two things: the contact offset is simply the offset at the moment of closing (corr 0.99; lag 2 steps), i.e. the policy commits with ~11 mm error and has essentially no proportional centring loop near the cube (slope 0.002–0.009 mm/step per mm), and scaling the gripper_to_cube inputs only buys premature closing (approach a7>0 fraction 0.12→0.23 at k=3) with negligible gain — that lever is dead, as the notes said. I therefore build Edit B now: rewrite the finger-position (and, if harmless, finger-velocity) input columns so the network reads only the symmetric component (separation), with a b0 correction so in-distribution inputs are unchanged; justification: Panda fingers are mechanically symmetric, training asymmetry never exceeded 0.021, and the counterfactual showed asymmetry is what suppresses lifting in ep6/16/18. The offline checks are: (i) forward pass with the new W0/b0 on raw observations must equal the old network on symmetrised observations (exact algebra), (ii) training actions essentially unchanged (<1% of steps with any change >0.1), (iii) target ep6/16/18 stuck phases produce lift-like commands (predicted dz ≈ +1 mm/step) while other target phases are unchanged. If (ii) fails or (iii) does not hold, I will not save it.

```python
W0o=load('W0'); b0o=load('b0')  # current (Edit A) weights
mean=NORM['obs_mean']; std=np.sqrt(NORM['obs_var']+NORM['epsilon'])
def symmetrise_pair(W0,b0,i,j):
    W0=W0.copy(); b0=b0.copy(); Wi=W0[:,i].copy(); Wj=W0[:,j].copy(); si,sj,mi,mj=std[i],std[j],mean[i],mean[j]
    W0[:,i]=Wi/2 - Wj*si/(2*sj); W0[:,j]=Wj/2 - Wi*sj/(2*si); b0+= -(mi+mj)/2*(Wi/si+Wj/sj)
    return W0,b0
W0b,b0b=symmetrise_pair(W0o,b0o,56,57)
W0bv,b0bv=symmetrise_pair(W0b,b0b,58,59)
print("finger norm means",mean[56:60],"stds",std[56:60])
Wpos=dict(W); Wpos['W0']=W0b; Wpos['b0']=b0b
Wall=dict(W); Wall['W0']=W0bv; Wall['b0']=b0bv
# (i) algebra check: new net on raw obs == old net on symmetrised obs (positions only)
ochk=np.concatenate([otg[6,300:320],otg[16,200:220],otr[3,80:100]])
print("algebra check max |diff| (pos):",np.abs(policy_act(Wpos,ochk)-policy_act(W,sym(ochk))).max())
# (ii) training change
Otr=otr.reshape(-1,60); a_base=policy_act(W,Otr)
for nm,Wx in [("pos-sym",Wpos),("pos+vel-sym",Wall)]:
    ax=policy_act(Wx,Otr); d=np.abs(ax-a_base)
    print("%s: train mean|da| %.4f  frac any>0.1 %.4f  frac any>0.3 %.4f  a7 flips %.4f"%(nm,d.mean(),(d.max(1)>0.1).mean(),(d.max(1)>0.3).mean(),(np.sign(ax[:,7])!=np.sign(a_base[:,7])).mean()))
# (iii) target phases: where do actions change? per episode, fraction of steps with any |da|>0.3 and predicted dz in stuck phases
for e in range(20):
    o=otg[e]; a0=policy_act(W,o); a1=policy_act(Wall,o); d=np.abs(a1-a0).max(1)
    ch=np.where(d>0.3)[0]
    msg="tg ep%2d: steps changed>0.3: %3d"%(e,len(ch))
    if len(ch): msg+=" (t %d..%d), mean dz orig %.2f -> new %.2f mm/step, a7 %.2f->%.2f, asym %.3f"%(ch[0],ch[-1],deef(a0[ch])[:,2].mean(),deef(a1[ch])[:,2].mean(),a0[ch,7].mean(),a1[ch,7].mean(),np.abs(o[ch,56]+o[ch,57]).mean())
    print(msg)
```