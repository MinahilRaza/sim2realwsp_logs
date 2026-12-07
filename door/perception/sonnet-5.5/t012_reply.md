HYPOTHESIS: The target's handle_pos sensor reads the true position plus a constant world-frame bias of +0.01 m in x plus 2.8 mm white noise. The bias, which shifts the policy's actions, causes the failures, and subtracting it at the input pathway is the best fix.

The comparison supports Edit B.

| Candidate | Pre-contact error (joint 3 / gripper) | All-phase corrupted-train error (joint 3 / gripper) |
|---|---|---|
| Original policy | 0.168 / 0.172 | 0.115 / 0.134 |
| Fix 2: rewire to door signals | 0.126 / 0.127 | 0.151 / 0.147 |
| Fix 3: output-side b2 shift | 0.071 / 0.066 | 0.068 / 0.075 |
| Edit B: input bias correction | 0.051 / 0.054 | 0.037 / 0.038 |

Fix 2 is bad because the handle-to-door offset is not rigid (residual std 9 mm, 9 mm and 6 mm, larger than the 2.8 mm sensor noise). Fix 3 leaves a state-dependent error because it is only a constant shift. The arm dynamics are identical in the first 30 steps (slopes agree to about 0.0003), so nothing else differs physically. The late-phase bias is 0.0109 ± 0.0005 and the pre-contact bias is 0.0100, so I'll use 0.0100.

Now I'll set the final value, 0.0100, and save it. Then I'll check by task phase where the actions change, and what the edited policy does in the stalled states of the failing target episodes, in particular the gripper action. If the hypothesis is right, the edit should change the actions there in the direction that gets the policy unstuck.

```python
W_B = make_bias_edit(W_orig, bx=0.0100)
save_edit('b0', W_B['b0'])
os.makedirs('/work/best_2', exist_ok=True)
for fn in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',fn), '/work/best_2/'+fn)
print('edited tensors:', edited(), ' max |b0 change|', np.abs(load('b0')-W_orig['b0']).max().round(3))
# phases on target obs
hq_t = f(O_tg,'handle_qpos')[...,0]; hg_t = hing_tg
Oall = O_tg.reshape(-1,64); hqf, hgf = hq_t.reshape(-1), hg_t.reshape(-1)
a_orig_t = policy_act(W_orig, Oall); a_B_t = policy_act(W_B, Oall)
ph = {'approach (hq<0.05,hinge<0.02)': (np.abs(hqf)<0.05)&(hgf<0.02),
      'turning (hq>=0.05,hinge<0.02)': (np.abs(hqf)>=0.05)&(hgf<0.02),
      'pulling (hinge>=0.02)': hgf>=0.02}
for k,m in ph.items():
    print(f'{k:34s} n={m.sum():6d} rms(edit-orig action) per dim', rms((a_B_t-a_orig_t)[m]), ' mean', (a_B_t-a_orig_t)[m].mean(0).round(3))
# stalled states in failing target episodes (hq<0.15, t in 150..450): original vs edit vs intended (clean reconstruction)
for e in [5,7,19]:
    ts = np.arange(150,450,50)
    Ot_e = O_tg[e,ts]; Oc_e = np.array([clean_target_obs(e,t) for t in ts])
    print(f'ep{e} hq', hq_t[e,ts].round(2))
    print('  gripper action: orig', policy_act(W_orig,Ot_e)[:,7].round(2), 'edit', policy_act(W_B,Ot_e)[:,7].round(2), 'intended(clean obs)', policy_act(W_orig,Oc_e)[:,7].round(2), 'recorded', A_tg[e,ts,7].round(2))
    print('  joint3 action: orig', policy_act(W_orig,Ot_e)[:,3].round(2), 'edit', policy_act(W_B,Ot_e)[:,3].round(2), 'intended', policy_act(W_orig,Oc_e)[:,3].round(2))
# successful-in-train rollouts: gripper action over time around first contact (training behaviour of policy) for reference
e=0; print('train ep0 gripper actions t=0..60 step5:', A_tr[e,0:60:5,7].round(2))
```