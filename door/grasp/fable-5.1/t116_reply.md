HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and eef arrival at the lever; the policy's own gripper command oscillates during opening, so a decisive-open readout from the network's opening-window detector units (136/250) keeps the finger moving at cap speed so the fingertip clears the lever, and closes firmly once the handle is turned.

While the fingers are mid-opening the edited command is now decisive in 97%/95% of steps (train/target; open in 99%), the worst episode 0.81, so the target fingers will run at their cap through the critical stretch. The onset shifts only slightly (median 5.4→6.2 cm, 3 steps earlier, inside the natural 4.3–8.1 cm range), but in a handful of slow-approach episodes (train 17/20/90, target 17) a sustained decisive open now appears at ≈11.5–12 cm, i.e. in the region where the arm has not seen open fingers. I will inspect these episodes' time courses (unit activations, d, finger state, old/new a7) to see whether that is a brief early burst or a true early opening, and how the original handled them; if it is systematic, I will consider reducing unit 136's weight slightly or adding a small far-phase compensation.

```python
for lab, o, e in [('train', otr, 17), ('target', otg, 17), ('train', otr, 90)]:
    X_ = o[e]; a_o = policy_act(W, X_); a_n = policy_act(Wn, X_); _, _, _, _, h1e, _ = policy_forward(W, X_)
    d = np.linalg.norm(X_[:, 10:13], axis=-1)
    print(f'{lab} ep{e}: t:d g0 | h136 h250 | a7 old>new')
    print(' '.join(f'{t}:{d[t]:.3f} {X_[t,60]:.3f}|{h1e[t,136]:+.2f},{h1e[t,250]:+.2f}|{a_o[t,7]:+.2f}>{a_n[t,7]:+.2f}' for t in range(20, 56, 2)))
```