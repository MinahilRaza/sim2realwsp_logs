HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy gates robot0's lift on robot0's finger velocity, so with slower fingers robot0's grip site rises during closing, and the grasp is missed (seeds 11, 65, 72) or made off-centre and later slips (56, 73, 79).

The closing-window statistic separates the failures clearly:
- In seeds 11, 65 and 72, robot0 rises 40-62 mm while its fingers are still closing and ends on nothing (gap 0.003-0.006). The original policy's summed lift intent over the window is +27 to +35 mm; under A it is +12.6 to +18.9.
- In seeds 56 and 79, the rise is 11 mm and the summed intent drops from +16.8 / +8.9 to +3.5 / -2.5 under A.
- The training median summed intent is -0.7 mm.

So A roughly halves the worst premature lifts. These open-loop numbers also overstate the residual: the recorded states carry the upward joint velocities that the original policy already built up, and those feed back into the lift. Before choosing a strength or a more targeted variant, I want to know which first-layer units carry the "robot0 fingers moving → hold robot0's arm" inhibition. For each unit I patch its value from the slow-closing reading (v = -0.04) to the training reading (v = -0.07) on training closing states, and measure the change in robot0's lift intent. If a few units carry most of the effect, a unit-level gain edit is possible. That edit would amplify only the lift-gating pathway and leave the other effects of finger velocity (e.g. on the approach) untouched.

```python
St_close = select(tr, range(100), lambda O,A,P,t: O[t,67]< -0.02 and (not P[t-1,2]) and O[t,2]-0.8<0.09 and (O[t,65]-O[t,66])>0.03)
print('n closing states', len(St_close))
def fwd(Wx, obs): return policy_forward(Wx, obs)
oa = St_close.copy(); oa[:,67]=-0.04; oa[:,68]=0.04
ob = St_close.copy(); ob[:,67]=-0.07; ob[:,68]=0.07
xa,pa0,ha0,pa1,ha1,outa = fwd(Worig, oa); xb,pb0,hb0,pb1,hb1,outb = fwd(Worig, ob)
la=lift_intent(np.clip(outa,-1,1)); lb=lift_intent(np.clip(outb,-1,1))
print('L0 at v=-0.04: %.2f, at v=-0.07: %.2f'%(la[0].mean(), lb[0].mean()))
Wo=Worig
def out_from_h0(h0):
    h1=np.tanh(h0@Wo['W1'].T+Wo['b1']); return np.clip(h1@Wo['W2'].T+Wo['b2'],-1,1)
contrib=[]
for j in range(256):
    h=ha0.copy(); h[:,j]=hb0[:,j]
    l0=lift_intent(out_from_h0(h))[0]
    contrib.append((l0-la[0]).mean())
contrib=np.array(contrib)
order=np.argsort(contrib)
w_eff = Wo['W0'][:,67]/s_all[67] - Wo['W0'][:,68]/s_all[68]
print('top units reducing L0 when v becomes -0.07:')
for j in order[:12]: print(j, 'dL0 %.3f'%contrib[j], 'w_eff %.1f'%w_eff[j], 'mean pre a %.2f b %.2f'%(pa0[:,j].mean(), pb0[:,j].mean()))
print('sum of single-unit contribs', contrib.sum().round(2), ' top12 sum', contrib[order[:12]].sum().round(2), ' positive sum', contrib[contrib>0].sum().round(2))
print('|w_eff| distribution', np.percentile(np.abs(w_eff),[50,90,99]).round(1))
```