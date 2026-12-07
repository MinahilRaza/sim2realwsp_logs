HYPOTHESIS: The only target difference is the corrupted carton-position observation (constant world bias b ≈ (+1.49, +1.50, 0) cm plus about 3 mm white noise, in milk_pos and, rotated by the gripper orientation, in milk_to_eef_pos). The bias, not the noise, drives the failures, and edit B (saved, copied to /work/best_1) removes it.

Under bias + noise with edit B, the gripper command differs in sign from the clean policy on only 0.3% of carton-holding steps and about 1% of approach steps, isolated single steps. The holding-phase command has a median magnitude of 1.0, and the joint-target jitter from noise is under 1 mrad per step, so the residual noise is unlikely to cause failures. A noise edit is not justified. Next I'll localise the bias effect inside the network, to name the responsible components and build a component-level alternative fix. I'll rank first-layer units by how much the bias shifts their activation |Δh0| on pre-grasp states. Then I'll correct only the top-k units, k = 5, 10, 20, 40, 80, and measure how much of the action error each subset removes. If a small set of units carries most of the effect, those are the relative-position units. If the effect is spread out, the input-level correction (B) is the natural way to fix it.

```python
# unit-level localisation of the bias effect
Xc = normalize(Otr.reshape(-1,64)); Xp = normalize(Opert.reshape(-1,64))
pre0_c = Xc@W_orig['W0'].T + W_orig['b0']; pre0_p = Xp@W_orig['W0'].T + W_orig['b0']
dh = np.abs(np.tanh(pre0_p)-np.tanh(pre0_c))
pref = pre.reshape(-1)
score = dh[pref].mean(0)
order = np.argsort(-score)
print('top units by mean |dh0| pre-grasp', order[:15], score[order[:15]].round(3))
print('fraction of total |dh0| in top 10/20/40:', [score[order[:k]].sum()/score.sum() for k in [10,20,40]])
# contribution split: m2e vs milk_pos per top unit
cm = np.abs(Xp[:, s_m]-Xc[:, s_m])@np.abs(W_orig['W0'][:, s_m]).T
for k in [5,10,20,40,80,256]:
    Wd = {kk: v.copy() for kk,v in W_orig.items()}
    sel = order[:k]
    Wd['W0'][sel] = WB['W0'][sel]; Wd['b0'][sel] = WB['b0'][sel]
    d = np.abs(act(Wd, Opert)-A0)
    print(f'correct top-{k} units only: |da| pre', d[pre][:,:7].mean().round(4), 'near', d[near][:,:7].mean().round(4), 'post', d[~pre][:,:7].mean().round(4))
```