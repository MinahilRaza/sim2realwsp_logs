HYPOTHESIS: The target gripper's fingers move ~2.5-3x slower. The policy's grasp-lift and release sequences are timed by its arm-motion state (joint velocities dominate both the close/lift switch and the open command), with only weak feedback from finger state. The slow fingers are still open when the hand starts lifting and still closed when the carton should drop.

The release field-swap again shows joint_vel as the largest single driver of the open command (+0.60 → +0.21 when swapped alone), with carton/joint position adding a little. a7 is mostly saturated during grasp (+2.95 median pre-clip) and carry (+2.26), and moderately so in approach and after place (~-0.6). Both gripper events are internal schedules carried by arm motion. A fix has to add or strengthen the policy's sensitivity to the finger state, so the arm waits for slow fingers. I'll look at how the network represents finger state: the first-layer units most driven by the gap direction (x60 up, x61 down) and the closing-velocity direction (x62, x63), and how strongly each feeds the lift population found in run 21 (via W1, projected on the z-proxy direction). Strong but small existing gap/velocity pathways into the lift population are the place to amplify. If they are absent, a new "wait for fingers" pathway would be an override.

```python
W0=W['W0']; W1=W['W1']
gapdir = W0[:,60]*(1/sd[60]) - W0[:,61]*(1/sd[61])   # d pre0 / d gap  (per metre of gap, each finger moves gap/2)
gapsens = (W0[:,60]/sd[60] - W0[:,61]/sd[61])*0.5     # per metre of gap
velsens = (W0[:,62]/sd[62] - W0[:,63]/sd[63])*0.5     # per m/s of gap velocity
# typical pre0 spread
Xtr = normalize(tr['obs'].reshape(-1,64)); P0 = Xtr@W0.T + W['b0']
print('pre0 std median', np.median(P0.std(0)).round(2))
# change in pre0 for a 0.03 m gap change, and for 0.04 m/s gap velocity
eff_gap = gapsens*0.03; eff_vel = velsens*0.04
for nm,eff in [('gap 0.03 m',eff_gap),('gapvel 0.04 m/s',eff_vel)]:
    o=np.argsort(-np.abs(eff))[:8]; print(nm, 'top h0 units', [(int(j), round(float(eff[j]),2)) for j in o])
# lift population vector in h1 space: units with |dc| large; define lift direction as mean(Hpost-Hpre)
liftvec = (Hpost-Hpre).mean(0)
# effect of each h0 unit on lift population: project W1 column onto liftvec (sign: + pushes towards lift)
h0_to_lift = liftvec @ W1   # per unit change in h0 -> change along liftvec (pre-tanh)
for nm,eff in [('gap',eff_gap),('vel',eff_vel)]:
    # approximate: change in h0 ~ eff * (1-h0^2) averaged near grasp
    H0g = np.array([h0r[k,t] for k,t in pre_idx])
    dh0 = eff*(1-H0g**2).mean(0)
    contrib = dh0*h0_to_lift
    o=np.argsort(-np.abs(contrib))[:8]
    print(nm, 'total push on lift direction (pre1 units, + = more lift) for +step:', round(float(contrib.sum()),2), ' top', [(int(j), round(float(contrib[j]),2)) for j in o])
print('lift direction norm^2 for reference: change between pre and post along liftvec of pre1', round(float(((Hpost-Hpre).mean(0)@liftvec)),2))
```