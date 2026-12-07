HYPOTHESIS: Lower gripper–handle friction in the target lets the lever slip in the hand. The slipped hand position (eef farther out along the lever, fingers more closed) puts the policy in states where it presses the handle much more weakly: ~6–10 vs 22–26 mm/step of commanded downward push and an outward instead of inward radial push. The handle stalls and the grip is lost.

Commanded eef "motion" (J·0.05·a) is really a force proxy, since the arm only moves ~1 mm/step while blocked. In training, turning involves a strong command to press the lever down (tangential −15 → −26), toward the pivot (radial −13 to −17) and outward (axial +19 → +34). In the target the same policy commands only −6 to −10 tangential, +2 to +5 radial and +2 to +16 axial. The weak turning is therefore mostly a policy reaction to different observations, not just physics. Next I'll localise which inputs cause the weaker push. For matched step pairs (same episode, same handle angle, target vs training), I'll swap one observation group at a time from the training state into the target state and measure how much of the commanded-force gap closes. The group that restores the training push is the input pathway to examine inside the network.

```python
Wc=current_weights()
def act(obs): return policy_act(Wc,obs)
groups={k:s for k,s in OBS_FIELDS.items()}
groups['joint_pos_all']=np.r_[14:35]
pairs=[]
for e in range(20):
    for hqv in [0.3,0.5,0.7,0.85]:
        mt=np.where((np.abs(O_tg[e,:,13]-hqv)<0.04)&(np.arange(500)>first[e])&(O_tg[e,:,6]<0.05))[0]
        mr=np.where((np.abs(O_tr[e,:,13]-hqv)<0.04)&(np.arange(500)>first[e])&(O_tr[e,:,6]<0.05))[0]
        if len(mt) and len(mr): pairs.append((e,mt[0],mr[0]))
print('pairs',len(pairs))
def force_lever(O,e,t,a):
    u,tt,n=lever_vecs(O,e); v=Jac(O[e,t,14:21])@(0.05*a[:7]); return np.array([v@u[t],v@tt[t],v@n[t]])*1000
base_tg=[];base_tr=[];sw={g:[] for g in groups}
for e,t,r in pairs:
    ot=O_tg[e,t].copy(); orr=O_tr[e,r]
    base_tg.append(force_lever(O_tg,e,t,act(ot[None])[0])); base_tr.append(force_lever(O_tg,e,t,act(orr[None])[0]))
    for g,s in groups.items():
        o2=ot.copy(); o2[s]=orr[s]; sw[g].append(force_lever(O_tg,e,t,act(o2[None])[0]))
bt=np.mean(base_tg,0); br=np.mean(base_tr,0)
print('target obs force',bt.round(1),' train obs force',br.round(1))
for g in groups: 
    f=np.mean(sw[g],0); print('%-18s'%g, f.round(1), ' gap closed tang %.2f ax %.2f'%((f[1]-bt[1])/(br[1]-bt[1]),(f[2]-bt[2])/(br[2]-bt[2])))
```