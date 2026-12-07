HYPOTHESIS: the target's handle-position observation carries a fixed world-frame +1.0 cm x bias plus ~3 mm i.i.d. noise; the bias moves the finger-opening point 1 cm toward the lever tip so the door-side finger hits the tip; subtracting the bias at the network input (b0 shift on channels 3 and 10) restores the training behaviour.

Larger clearance at finger opening is never fatal in training but costs time (t_turn 88 vs 75 steps, return 347 vs 370 for the 3.3–4 cm vs 2–2.7 cm bins), so an extra margin beyond the measured bias trades speed for a slightly smaller noise tail; the action deviations on clean training observations grow proportionally with the shift (a7/a3 RMS 0.16 → 0.21 → 0.33 for 1.0/1.3/2.0 cm). To have a mechanistically different alternative to compare with, I will localise the gripper-opening decision inside the network: which second-layer units change a7 between the approach states and the states just before the fingers open, and how sensitive those units are to the handle x channels (finite-difference of their pre-activations to a +1 cm handle shift). A decision-only fix (shifting those units' thresholds) would delay the opening without correcting the arm's aim; comparing it with A tells whether the full input correction is needed.

```python
# collect training states: approach (t in [20, t_open-10]) vs about-to-open (t_open-5 .. t_open)
S_app=[]; S_opn=[]
for e in range(100):
    to=int(st_tr.set_index('ep').loc[e,'t_fingers_open'])
    S_app.append(tr['obs'][e,20:max(21,to-10)]); S_opn.append(tr['obs'][e,max(0,to-6):to])
S_app=np.concatenate(S_app); S_opn=np.concatenate(S_opn)
x_a,p0a,h0a,p1a,h1a,out_a = policy_forward(Wo,S_app); x_o,p0o,h0o,p1o,h1o,out_o = policy_forward(Wo,S_opn)
print("a7 mean approach", out_a[:,7].mean().round(3), " about-to-open", out_o[:,7].mean().round(3))
W2=Wo['W2']; contrib = W2[7]*(h1o.mean(0)-h1a.mean(0))
order=np.argsort(contrib)
print("h1 units lowering a7 most (open decision):", order[:10], contrib[order[:10]].round(3))
print("h1 units raising a7 most:", order[-5:], contrib[order[-5:]].round(3))
print("total change", contrib.sum().round(3), " top-10 share", contrib[order[:10]].sum().round(3))
# sensitivity of these units' pre-activations to +1cm handle x (finite difference) at about-to-open states
Sb=S_opn.copy(); Sb[:,[3,10]]+=0.01
_,_,_,p1b,_,outb = policy_forward(Wo,Sb)
dp = (p1b-p1o).mean(0)
print("mean Δpre1 for +1cm bias, top open-units:", dp[order[:10]].round(3), " their pre1 mean:", p1o.mean(0)[order[:10]].round(2), " std:", p1o.std(0)[order[:10]].round(2))
print("a7 change due to +1cm at about-to-open states:", (outb[:,7]-out_o[:,7]).mean().round(3))
# how many h1 units have |Δpre1|>0.1 ?
print("number of h1 units with |Δpre1|>0.1:", (np.abs(dp)>0.1).sum(), " >0.2:", (np.abs(dp)>0.2).sum())
```