HYPOTHESIS: the dominant failure mode, in both environments, is an absorbing "closed on nothing" state. The cube is lost (missed, slipped or knocked away), the fingers close completely (finger sum ≈ 1 mm), a7 sticks at +0.5 to +1.0, and the arm freezes (mean |arm action| 0.005–0.03). The policy reads the closed fingers as "I'm holding the cube" and never reopens. This accounts for 5 of the 9 train failures (eps 22, 57, 65, 89, plus 8/86 partly) and for target ep 15. The target loses the cube more often (4/20 episodes have such periods vs 12/100 in train), so it falls into the trap more often.

To check causally whether the finger-position inputs hold the policy in that state, I'll run counterfactual forward passes on the recorded stuck states (target ep 15, train eps 22/57/65/89). I'll vary only the two finger positions (and finger velocities) from closed to open and look at a7 and the arm actions.

```python
stuck = []
for nm_,O,eps in (('tg',TG_O,[15]),('tr',TR_O,[22,57,65,89])):
    for e in eps:
        fs = (O[e,:,56]-O[e,:,57])*1000
        idx = np.where(fs<3)[0]; idx=idx[idx>150]
        if len(idx): stuck.append((nm_,e,idx[len(idx)//2], idx[0], idx[-1]))
print(stuck)
def policy_out(o): 
    return act_x(normalize(o))[0]
for nm_,e,t,t0,t1 in stuck:
    O = TG_O if nm_=='tg' else TR_O; A = TG_A if nm_=='tg' else TR_A
    o = O[e,t].copy()
    print(f'--- {nm_} ep{e} t={t} (stuck from {t0} to {t1}); recorded a7={A[e,t,7]:.2f}, arm|a|={np.abs(A[e,t,:7]).mean():.3f}; g2c(cm)={np.round(o[7:10]*100,1)}; f=({o[56]*1000:.1f},{o[57]*1000:.1f}); fvel={o[58:60]}')
    for f in [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04]:
        o2=o.copy(); o2[56]=f; o2[57]=-f
        a=policy_out(o2); print(f'  fingers +-{f*1000:4.1f}mm -> a7={a[7]:+.2f} arm|a|={np.abs(a[:7]).mean():.3f}  arm={np.round(a[:7],2)}')
```