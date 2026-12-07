HYPOTHESIS: Lower gripper–handle friction in the target. Turning the lever depends on friction at the finger pads, so the hand slides instead of turning it. The policy then reacts to the resulting observations (fingers closing, hand offset on the lever) by pressing down and squeezing less, and the handle stalls before the latch releases.

The gripper behaves like a sign-driven actuator. A direct model on sign(a7) fits free-space finger motion best (R² 0.88 vs 0.72 for a7's value and ~0.53 for slow integrators): a7 > 0 drives the fingers closed, a7 < 0 open, regardless of magnitude. In training the policy's a7 hovers around zero during contact, so its squeeze is intermittent. A consistently positive a7 in contact would be one physically motivated compensation for lower friction (more normal force means more friction). The other is the arm's downward press. To decide which network components to edit, I'll attribute the action gap on the 72 matched state pairs to the second hidden layer. For each unit I compute its contribution W2[:,j]·(h1_train − h1_target), projected onto the lever-frame forces and a7. Then I'll check whether a few units, a "turning/hold" pathway, carry most of the gap.

```python
H_tg=[];H_tr=[];Fproj=[]
for e,t,r in pairs:
    _,_,_,_,h1t,outt=policy_forward(Wc,O_tg[e,t][None]); _,_,_,_,h1r,outr=policy_forward(Wc,O_tr[e,r][None])
    H_tg.append(h1t[0]);H_tr.append(h1r[0])
    u,tt,n=lever_vecs(O_tg,e); Jq=Jac(O_tg[e,t,14:21])*0.05*1000
    Fproj.append(np.stack([u[t]@Jq, tt[t]@Jq, n[t]@Jq]))  # 3x7 map from a[:7] to lever force
H_tg=np.array(H_tg);H_tr=np.array(H_tr);Fproj=np.array(Fproj)
W2=load('W2'); dH=H_tr-H_tg
# contribution of unit j to lever force gap: mean over pairs of Fproj @ W2[:7,j]*dH[:,j]
contrib=np.einsum('pfa,aj,pj->pfj',Fproj,W2[:7],dH).mean(0)  # 3 x 256
contrib_g=(W2[7][None,:]*dH).mean(0)
tot=contrib.sum(1); print('total gap rad/tang/ax',tot.round(1),' a7 gap %.2f'%contrib_g.sum())
for k,nm in enumerate(['rad','tang','ax']):
    idx=np.argsort(-np.abs(contrib[k]))[:10]; print(nm,'top units',idx,'contrib',contrib[k,idx].round(2),'top10 share %.2f'%(contrib[k,idx].sum()/tot[k]))
idx=np.argsort(-np.abs(contrib_g))[:10]; print('a7 top units',idx,contrib_g[idx].round(3))
```