HYPOTHESIS: The target gripper's integrated command runs about 3x slower. On release, cartons are let go about 13 steps late along the -x sweep. On closing, the fingers take about 14 steps instead of about 6, and the finger-speed-keyed closing behaviour is under-driven, so the hand moves before two-pad contact and tips the carton.

Run 93 settles the early-drop question for the release lead. I assumed a saturated slow-gripper command and a release 14–18 steps after the first sustained open command. Under that assumption, no training trajectory lands outside for any c up to 1.5. In at most 9 of 75 the lead brings the target-gripper release before the training release. So the unit-235 lead does not add early drops in target conditions.

Combined with run 87 (all 8 target carries inside at c=1.25, seeds 4 and 17 near x≈-0.03 instead of -0.12) and run 88 (training environment 74 of 75 inside), I choose c=1.25.

Now I save candidate 1 = E1 (finger-speed input gain k=2.5, set from the measured speed ratio of 2.3–3 and the run-91 range check) + R235 (c=1.25). I also back it up and measure where the actions change. The fix is clean if the changes are confined to the closing window (E1, target) and the approach-to-release window (R235). Elsewhere I want near-zero arm change and no flips of the gripper sign: before the close, during carry far from the target, and during the target release dead time.

```python
import os, shutil
k=2.5; c=1.25
mu=NORM['obs_mean'][62:64]; sd=np.sqrt(NORM['obs_var'][62:64]+NORM['epsilon'])
W0n=W0o['W0'].copy(); b0n=W0o['b0'].copy()
b0n += (k-1)*W0o['W0'][:,62:64]@(mu/sd); W0n[:,62:64] = W0o['W0'][:,62:64]*k
W2n=W0o['W2'].copy(); b2n=W0o['b2'].copy()
W2n[7,235] -= c; b2n[7] -= c*0.99
save_edit('W0',W0n); save_edit('b0',b0n); save_edit('W2',W2n); save_edit('b2',b2n)
os.makedirs('/work/best_1',exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f),'/work/best_1/')
WC=current_weights(); print("edited:",edited())
def phase_map(d,eps,W):
    acc={k_:[[],[]] for k_ in ['pre-close','closing','carry','release','post']}
    for e in eps:
        o,a,ph=d['obs'][e],d['actions'][e],d['phases'][e]
        tc=first_close(d,e); t0=open_cmd(o,a,ph); g=d['phase_first_step'][e][1]
        tf=finger_open_step(o,t0) if t0>0 else -1
        aO=policy_act(W0o,o); aN=policy_act(W,o)
        darm=np.abs(aN[:,:7]-aO[:,:7]).mean(1); flip=(np.sign(aN[:,7])!=np.sign(aO[:,7]))
        lab=np.array(['post']*500,dtype=object)
        if tc>0: lab[:tc]='pre-close'; end_cl=(g+10) if g>0 else min(tc+25,500); lab[tc:end_cl]='closing'
        else: lab[:]='pre-close'
        if t0>0:
            st=(g+10) if g>0 else tc+25; lab[st:max(t0-15,st)]='carry'; lab[max(t0-15,st):(tf+5 if tf>0 else t0+25)]='release'
        for k_ in acc: m=lab==k_; acc[k_][0]+=list(darm[m]); acc[k_][1]+=list(flip[m])
    return {k_:(np.mean(v[0]) if v[0] else np.nan, np.mean(v[1]) if v[1] else np.nan, len(v[0])) for k_,v in acc.items()}
for nm,d,eps in [('TRAIN',tr,range(100)),('TARGET',tg,range(20))]:
    pm=phase_map(d,eps,WC)
    print(nm," | ".join(f"{k_}: |darm| {v[0]:.3f} a7flip {v[1]:.3f} (n={v[2]})" for k_,v in pm.items()))
```