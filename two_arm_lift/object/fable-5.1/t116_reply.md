HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

The low-lift onset was the single half-on gate step (0.49) of seed 19; at the following fully-on steps the net lift is +15…+22 mm/step, and the two weak arm1 cases (policy elbow already at −1) still lift +5…+13 mm/step and have the strongest upward quasi-static force. Candidate 5 therefore stands. For the final record I will run one consolidated check of the saved edit on all recorded data: gate activity by phase in the target episodes (must be zero while grasped/holding, like in training), the stall coverage, action deviation in gate-off states, and a summary of the three fundamentally different candidates (hop with pinv +z direction, shoulder+wrist float, shoulder+elbow float with gripper-open condition) for the final answer.

```python
Wfin={n:load(n) for n in NAMES}
summary=[]
for lab,O,PH,g0_,g1_ in (('train',O_tr,PH_tr,*gate_act(O_tr,Wfin)),('target',O_tg,PH_tg,*gate_act(O_tg,Wfin))):
    for r,garr in ((0,g0_),(1,g1_)):
        on_=garr>0; grasped=PH[:,:,2+r]; lifted=PH[:,:,4]; did=grasped.any(1); first_g=grasped.argmax(1)
        tt=np.arange(500)[None,:]; pre=(tt<first_g[:,None])&did[:,None]
        summary.append((lab,r,round(float(on_[pre].mean()),4) if pre.any() else np.nan, round(float(on_[grasped].mean()),4), round(float(on_[lifted].mean()),4), int(on_.sum())))
print(pd.DataFrame(summary,columns=['env','arm','on_frac_pregrasp(grasping eps)','on_frac_grasped','on_frac_lifted','on_steps']).to_string())
# candidates comparison on stall onsets + gate-off deviation
cands={'cand1 hop (best_1)':{n:np.load(f'/work/best_1/{n}.npy') for n in NAMES},'cand2 float sh+wr (best_2)':{n:np.load(f'/work/best_2/{n}.npy') for n in NAMES},'cand5 float sh+elbow+gripper (edited)':Wfin}
for nm,Wc in cands.items():
    g0c,g1c=gate_act(O_tg,Wc); g0r,g1r=gate_act(O_tr,Wc)
    cov=[(g0c if r==0 else g1c)[int(np.where(tg['seed']==s)[0][0]), int(dtg[(dtg.seed==s)&(dtg.arm==r)].t0.iloc[0])]>0 for s,r,o in stall_states]
    M=np.array([np.r_[handle_frame(o,r)@intended_batch(o[None],policy_act(Wc,o[None]),r)[0]*1000] for s,r,o in stall_states])
    Fm=np.array([ (lambda q,Bp,yw,a_: handle_frame(o,r)@(np.linalg.pinv(jac(q,Bp,yw).T)@(2.5*a_)))(o[19:26] if r==0 else o[69:76], *BASE[r], policy_act(Wc,o[None])[0][0:7 if r==0 else slice(8,15)] if r==0 else policy_act(Wc,o[None])[0][8:15]) for s,r,o in stall_states])
    ao=policy_act(Worig,O_tr.reshape(-1,119)); an=policy_act(Wc,O_tr.reshape(-1,119)); off=(np.maximum(g0r,g1r)<-0.9).reshape(-1)
    t0_tg=int((g0c[:,0]>0).sum()+(g1c[:,0]>0).sum())
    print(f'{nm}: stall onsets gate-on {int(np.sum(cov))}/21; motion when on med [in,al,up] {np.round(np.median(M,0),1)}; qs force med {np.round(np.median(Fm,0),1)} (up min {Fm[:,2].min():.1f}); train gate-off mean|da| {np.abs(an-ao)[off].mean():.4f}; target arms gate-on at t=0: {t0_tg}; train on-steps {int((g0r>0).sum()+(g1r>0).sum())}')
```