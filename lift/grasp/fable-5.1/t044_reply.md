HYPOTHESIS: Rigid contacts in the target make the learned grasp geometry (arbitrary yaw, ~1 cm offset, no fine centring) fail: corner grasps slip out while the policy drifts and chatters the gripper, and wedged/asymmetric finger states leave the network in input regions it never saw (asymmetric finger positions, cube on its side), where it freezes or refuses to lift.

The time series confirm the pop-out mechanics: in ep0/ep8 the fingers stop at the cube's diagonal (separation 5.5/4.9 cm instead of the 2.4–1.5 cm the training policy saw after sinking in), the cube is lifted within ~5 steps, and 20–50 steps later it slides out of the corner contacts while the arm drifts ~4 cm laterally and a7 chatters around zero; the training twin of ep0 at the same times shows the fingers still sinking (0.0266→0.0239). Wrist alignment is ruled out (previous run), so I now test the asymmetric-finger hypothesis for ep6/ep16/ep18 more carefully: I fit a linear data model from joint actions to the eef displacement (for interpretation only) and use it to read whether symmetrising the finger inputs turns the stuck actions into lift motions, and I measure how rare finger asymmetry is in training to justify treating it as an uninformative input. If symmetrised inputs produce upward eef motion in the ep6 hold and in the wedge states, a symmetric-gripper input edit (W0 columns 56/57 rewritten to read only the separation) becomes a candidate; if not, I will turn to the gripper-decisiveness and centring-gain alternatives.

```python
# linear data model: d_eef(t+1) ~ J a(t) + c, fitted on training data near grasp configs (interpretation only)
X=[];Y=[]
for e in range(100):
    o=otr[e]; a=atr[e]; t=np.arange(60,499)
    X.append(a[t,:7]); Y.append(o[t+1,45:48]-o[t,45:48])
X=np.vstack(X); Y=np.vstack(Y)
Xa=np.hstack([X,np.ones((len(X),1))]); J,_,_,_=np.linalg.lstsq(Xa,Y,rcond=None)
pred=Xa@J; r2=1-((Y-pred)**2).sum(0)/((Y-Y.mean(0))**2).sum(0); print("R2 of eef displacement model (x,y,z):",np.round(r2,3))
def deef(acts): return np.hstack([acts[:,:7],np.ones((len(acts),1))])@J*1000  # mm/step
asym_tr=(otr[:,:,56]+otr[:,:,57]); print("train |g0+g1| pct 99/99.9/max:",np.percentile(np.abs(asym_tr),[99,99.9]),np.abs(asym_tr).max())
def sym(o):
    s=o.copy(); sep=o[...,56]-o[...,57]; s[...,56]=sep/2; s[...,57]=-sep/2; return s
for e,(ta,tb) in {6:(300,500),16:(200,500),18:(150,400),15:(200,500)}.items():
    o=otg[e,ta:tb]; a0=policy_act(W,o); a1=policy_act(W,sym(o))
    print("tg ep%d t%d-%d fingers %s cube z %.3f eef z %.3f | orig dz %.2f mm/step a7 %.2f | sym dz %.2f mm/step dxy %s a7 %.2f"%(e,ta,tb,np.round(o[:,56:58].mean(0),4),o[:,2].mean(),o[:,47].mean(),deef(a0)[:,2].mean(),a0[:,7].mean(),deef(a1)[:,2].mean(),np.round(deef(a1)[:,:2].mean(0),2),a1[:,7].mean()))
# reference: lift phase in target successes
for e in [1,7,12]:
    s=grasp_stats(otg,atg,e); t=np.arange(s['t_close']+3,s['first_lift']+5); a=atg[e,t]
    print("tg ep%d lift phase: pred dz %.2f mm/step, actual dz %.2f, a7 %.2f"%(e,deef(a)[:,2].mean(),(otg[e,t[-1]+1,47]-otg[e,t[0],47])/len(t)*1000,a[:,7].mean()))
# effect of symmetrisation on training rollouts (should be ~nil)
a_tr0=policy_act(W,otr.reshape(-1,60)); a_tr1=policy_act(W,sym(otr.reshape(-1,60)))
print("train: mean|da| %.4f, frac steps with any |da|>0.1: %.4f, a7 sign flips %.4f"%(np.abs(a_tr1-a_tr0).mean(),(np.abs(a_tr1-a_tr0).max(1)>0.1).mean(),(np.sign(a_tr1[:,7])!=np.sign(a_tr0[:,7])).mean()))
```