HYPOTHESIS: The target cube is about 3x heavier, so diagonal grasps slip out much more often. Target losses then come mostly from post-failure deadlocks the policy never escapes, such as ep15 hovering closed on nothing. Slower creep and sag in held cubes only erode the height margin.

The unit-level breakdown shows the cube-height and slip sensitivities spread thinly over many h1 units (each ≤0.03 mm/step per mm). There is no compact hold unit whose cube-z input could be rescaled, and a cube-z gain without gating would shift the reach phase badly, because cz is 4 cm lower there. For the margin problem, Fix A's +1.65 mm/step against a whole-drop loop gain of 0.58 already raises the held cube by about 2.8 mm, roughly half of the target's 5.7 mm deficit. The larger loss (3 of 20 episodes) is never lifting, and ep15 is a closed-empty deadlock: fingers shut on nothing (w = 0.001), hovering 5 cm above the cube with a7 ≈ +0.55, for 350 steps. In target ep0 and ep8 the same state was escaped, because once the fingers opened slightly a7 turned strongly negative and the policy re-grasped. So I will test whether the deadlock is bistable. On the ep15 deadlock states, on the closed-empty states that recovered, and on cube-holding states, I will sweep the finger opening w in the observation (0.001 to 0.08) and record a7 and the vertical command. If a7 turns negative above a small opening in the deadlock states while holding states stay positive at cube widths, a small width-gated "open when fingers are shut on nothing" bias would push the policy over into its own re-grasp behaviour.

```python
def set_w(S,w):
    Sc=S.copy(); Sc[:,56]=w/2; Sc[:,57]=-w/2; Sc[:,58]=0; Sc[:,59]=0; return Sc
sets={'tg15 deadlock t200-480':Otg[15,200:480:10], 'tg15 early empty t125-150':Otg[15,125:150:3],
      'tg0 empty before reopen t160-172':Otg[0,160:172:2],'tg8 empty before reopen t130-140':Otg[8,130:141:2]}
# training closed-empty deadlocks
dl=[]
for i in range(100):
    X=Otr[i]; w_=X[:,56]-X[:,57]
    if (w_[-100:]<0.01).all() and X[-1,2]<0.83: dl.append(X[-100::10])
sets['train closed-empty deadlocks (last100)']=np.concatenate(dl); print("n train deadlock eps", len(dl))
sets['held cube (train)']=Str[::20]; sets['held cube (target)']=held_states(Otg,range(20),step=20)
ws=[0.001,0.003,0.006,0.01,0.015,0.02,0.03,0.045,0.06,0.08]
print("w:      "+" ".join(f"{w:6.3f}" for w in ws))
for nm,S in sets.items():
    a7s=[policy_act(Wor,set_w(S,w))[:,7].mean() for w in ws]
    print(f"{nm:38s} recorded w {np.mean(S[:,56]-S[:,57]):.3f} a7: "+" ".join(f"{v:+6.2f}" for v in a7s))
```