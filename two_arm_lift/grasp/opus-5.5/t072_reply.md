HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 70 rules out a clean repurposing. No unit is dead: the least influential h1 unit still has an activation std of 0.58, so repurposing would remove real function. It also limits a pre-shape aperture: grasps engage the handle at gaps up to 0.039 m (p90) and 0.052 m (max), and holding gaps reach 0.047 m. A pre-grasp aperture around 0.06 m leaves only about 0.5-1 cm of clearance for the widest grasps.

A variant inside the network remains possible. If the anticipation gate fell off sharply as the fingers pass about 0.055-0.06 m, the sign-driven gripper would dither near that aperture during a hover. The final close would then start from a pre-shaped aperture rather than completing early. F1g's gate units are phase-driven, which is why the modelled fingers kept closing in hover states.

I will measure the network's own gap perception with counterfactuals. In near-handle pre-onset states, and in hold states for comparison, I set robot0's finger gap to fixed values (finger velocity 0) and record every h1 unit's response, as well as a7 itself. I am looking for units that change strongly between gaps 0.08 and 0.045 in the pre-grasp context and barely at all in the hold context. Such units can make the gate gap-selective without repurposing.

```python
nearpre_tg=pre_tg_m&(d0of(obs_tg)<0.06)
S_pre=np.r_[obs_tr[pre_tr_m&(d0of(obs_tr)<0.06)], obs_tg[nearpre_tg]]
rng=np.random.default_rng(0); S_pre=S_pre[rng.choice(len(S_pre),min(2000,len(S_pre)),replace=False)]
S_hold=np.r_[obs_tr[holdm], obs_tg[ph_tg[...,2]&ph_tg[...,4]]]; S_hold=S_hold[rng.choice(len(S_hold),2000,replace=False)]
gvals=[0.08,0.07,0.06,0.055,0.05,0.045,0.04,0.03,0.022]
def h1_at_gap(S, g):
    o=S.copy(); o[:,65]=g/2; o[:,66]=-g/2; o[:,67]=0; o[:,68]=0
    _,_,_,_,h1,out=policy_forward(W_orig,o); return np.asarray(h1), np.asarray(o@np.zeros(119)) if False else pre_out(W_orig,o[:,None,:])[:,0,7]
Rp=[];Rh=[];P7p=[];P7h=[]
for g in gvals:
    h,p=h1_at_gap(S_pre,g); Rp.append(h.mean(0)); P7p.append(np.median(p))
    h,p=h1_at_gap(S_hold,g); Rh.append(h.mean(0)); P7h.append(np.median(p))
Rp=np.array(Rp); Rh=np.array(Rh)
print('a7 pre-activation median vs counterfactual gap, pre-onset:', dict(zip(gvals,np.round(P7p,2))))
print('                                              hold     :', dict(zip(gvals,np.round(P7h,2))))
i08,i045,i03=gvals.index(0.08),gvals.index(0.045),gvals.index(0.03)
resp=Rp[i08]-Rp[i045]; holdresp=np.abs(Rh[i03]-Rh[gvals.index(0.022)])+np.abs(Rh[i03]-Rh[i045])
sc=np.abs(resp)-holdresp
print('units: pre-onset response (gap .08 -> .045), hold response, curve over gvals (pre-onset)')
for j in np.argsort(-sc)[:10]:
    print(f' {j:3d} resp {resp[j]:+.2f} holdresp {holdresp[j]:.2f} W2[7] {W_orig["W2"][7,j]:+.3f} curve {Rp[:,j].round(2)}  hold-curve {Rh[:,j].round(2)}')
```