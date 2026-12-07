HYPOTHESIS: The target handle has a return spring (with stiction) that the training handle lacks, so the lever no longer props the fingers open during turning and pulling. The policy's gripper loop closes them, and its finger-width-gated turning and pulling drives collapse. Candidate 1 (A248, δ 0.6) restores open fingers in those phases through the policy's own "handle engaged" unit.

The per-episode check holds up. In every one of the 20 target episodes, 95-100% of turn and pull states now command the fingers open at a narrow width. Training approach behaviour is nearly untouched: at most 3.3% of approach gripper commands change sign in any episode, in 11 of 100 episodes above 2%. The gate unit sits at a median of -0.88 before contact, with one episode reaching 0.48.

That partial pre-contact activation is the one fragility: the whole fix rests on a single unit. A gate spread over two phase units, 248 (switches on early) and 2 (stays off before contact and in the hold phase), could be more robust to placements where one unit misbehaves. I will compare a split gate (248 at δ 0.4 plus unit 2 at δ 0.3) with candidate 1 on the same metrics. The metrics are target turn and pull drive with per-episode minimum, training approach sign flips (maximum per episode), pre-contact gate activation, and training pull and open-phase changes. I would switch only if the split gate is at least as strong in the target with clearly fewer approach-phase side effects.

```python
def gate_edit_multi(pairs):
    W=Wcopy()
    for j,d in pairs:
        c=H1['approach'][:,j].mean(); W['W2'][7,j]-=d; W['b2'][7]+=d*c
    return W
Wsplit=gate_edit_multi([(248,0.4),(2,0.3)])
for nm,Wd in [('A248_0.6',Wcur),('split',Wsplit)]:
    oo=policy_forward(Wd, otr.reshape(-1,64))[5].reshape(100,500,8)
    fl=np.array([(np.sign(oo[e,lab_tr[e]=='approach',7])!=np.sign(o0[e,lab_tr[e]=='approach',7])).mean() for e in range(100)])
    per=[]
    for e in range(20):
        Xe=otg[e][lab_tg[e]=='turn']
        if len(Xe)<20: continue
        Xe=Xe[np.random.default_rng(e).choice(len(Xe),min(150,len(Xe)),replace=False)]; per.append((cl_actions(Wd,Xe)@u).mean())
    At=cl_actions(Wd,tgsub_t); Ap=cl_actions(Wd,Xtgp)
    tr_ch={p: round(float(np.abs(train_cl_actions(Wd,X)[:,:7]-A[:,:7]).mean()),3) for p,(X,A) in trsub.items()}
    print(f'{nm:9s} TG turn {(At@u).mean():.2f} (per-ep min {np.min(per):.2f}) pull {(Ap@u_pull).mean():.2f} | TRAIN appr flips max/ep {fl.max():.3f} mean {fl.mean():.4f} | TRAIN |da| {tr_ch}')
print('unit 2 pre-contact max per ep', np.max([h1all[e,(otr[e,:,hq][:,0]<0.005)&(np.linalg.norm(otr[e,:,S("handle_to_eef_pos")],axis=-1)>0.06),2].max() for e in range(100)]).round(2))
```