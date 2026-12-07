HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy uses robot0's finger velocity as a "gripper busy, hold the arm" signal, so the slower target fingers under-signal "busy" and robot0 lifts during closing before it has clamped the handle.

A is saved and backed up, and the saved tensors match the candidate exactly. Next comes robustness. The true speed ratio in other target episodes, or under slightly different conditions, may not be exactly 1.8. So I want to see how the key late-closing statistic and the training-environment side effects change across strengths k = 1.4, 1.8, 2.2 and 2.6. This is a sensitivity check only; k stays at the physically measured value. I also need to confirm two properties of A:
- it is exactly neutral whenever robot0's fingers are still (all hold states and fingers resting on the handle), so the lift is never blocked once the grasp is made;
- the momentum-frozen closing-window sums move smoothly with k rather than flipping.

A smooth, monotone response with k = 1.8 near the training reference would indicate a robust fix.

```python
St_still_all = np.concatenate([select(d, eps, lambda O,A,P,t: abs(O[t,67])<1e-4 and abs(O[t,68])<1e-4) for d,eps in [(tr,range(0,100,4)),(tg,range(20))]])
print('still states', len(St_still_all), 'max |da| under A', np.abs(policy_act(WA,St_still_all)-policy_act(Worig,St_still_all)).max())
for k in [1.4,1.8,2.2,2.6]:
    Wk=scale_inputs(Worig,[67,68],k)
    r=[]
    for nm,S in [('train',Ltr),('target',Ltg)]:
        l0=lift_intent(policy_act(Wk,S))[0]; r.append(f'{nm} L0 {l0.mean():+.2f} frac>0 {np.mean(l0>0):.2f}')
    fz=frozen_window_sums(tg,range(20),[('k',Wk)])
    ac=action_change(Wk,tr,range(0,100,2))
    print(f'k {k}: '+' | '.join(r)+f' | target shift-failure windows pos {fz[fz.ep.isin([13,14,15,17,18,19])].pos_k.mean():.2f} | train approach dmax {ac.loc["approach","r0_mean"]:.3f} held {ac.loc["held_high","r0_mean"]:.3f}')
```