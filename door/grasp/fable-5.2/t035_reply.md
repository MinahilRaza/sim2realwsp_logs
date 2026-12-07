HYPOTHESIS: The policy reads the gripper's state almost entirely from finger 1; with the target's weak fingers, finger 0 (the one that meets and carries the handle) behaves differently from finger 1: on entry it stalls or is pinned against the handle face while finger 1 opens, so the policy thinks the gripper is open and keeps pushing forward, which holds the weak finger by friction; in the pull it is forced fully open while finger 1 closes on nothing, so the policy thinks the grasp is empty and pulls 20-30% less.

The traces of target episode 7 show the pinned case clearly: from t=32 the tip of finger 0 rests on the handle face during the sweep (the handle angle rises to 0.08), finger 0 stays at zero for about 55 steps while finger 1 opens fully and the arm keeps pushing, and only when the contact relaxes at about t=88 does finger 0 open and the grasp proceed. The training twin touches the handle the same way at t=32-36 but its strong finger opens through the contact within a few steps. So in both stall types the forward push is what holds the weak finger, and holding back or retreating a little in depth is the appropriate reaction; it also shows that opening the gripper earlier would not help the pinned cases, since the contact happens during the sweep before opening begins. I will now assemble the full candidate (re-read share 0.28 plus the lag detector with a 2.5 cm response) and check it against the remaining failure: the commanded pull over time in target episode 1 and the other weak holds, compared with the training twins, and for comparison the same with a larger share of 0.5.

```python
WFULL, v_full = build_gate2(WB, 0.025, 0.0035, 0.00125, 5.0, 30.0, REF)
WB5 = reread_weights(W, 0.5); WFULL5,_ = build_gate2(WB5, 0.025, 0.0035, 0.00125, 5.0, 30.0, REF)
ts = [170,190,210,230,250,280,320,400,499]
for e in [1,16,10,18]:
    ot = a_out(W,To[e]); og = a_out(W,Go[e]); oe = a_out(WFULL,Go[e]); oe5 = a_out(WFULL5,Go[e]); oet = a_out(WFULL,To[e])
    print(f'ep {e}: t | hinge(train) pull(train base -> train edited) | hinge(target) pull(target base -> edited 0.28 -> edited 0.5) | a7 target base -> edited')
    for t in ts:
        print(f'   t={t:3d} | {To[e,t,6]:.3f} {1000*pull_rate(ot[t]):+6.1f} -> {1000*pull_rate(oet[t]):+6.1f} | {Go[e,t,6]:.3f} {1000*pull_rate(og[t]):+6.1f} -> {1000*pull_rate(oe[t]):+6.1f} -> {1000*pull_rate(oe5[t]):+6.1f} | {og[t,7]:+.2f} -> {oe[t,7]:+.2f}')
# hold-phase summary both envs
for name,O in [('train',To),('target',Go)]:
    m = phases(O)['hold hinge>.3']; S = O[m]; S = S[np.random.RandomState(0).choice(len(S),5000,replace=False)]
    print(name, 'hold: pull base %.1f | reread0.28+gate %.1f | reread0.5+gate %.1f ; pull-phase:' % tuple(1000*pull_rate(a_out(w,S)).mean() for w in [W,WFULL,WFULL5]),
          ' '.join('%.1f' % (1000*pull_rate(a_out(w,O[phases(O)['pull hinge .05-.3']])).mean()) for w in [W,WFULL,WFULL5]))
```