HYPOTHESIS: The target changes contact physics (handle or finger geometry, friction or compliance), so the arm's contact with the handle differs from training, and the grasp or turn does not hold long enough to open the door.

In run 5, matched episodes were identical until a contact-like event, with the first difference in `joint_acc` after an identical action. In episode 0 the training arm hits the handle at t≈19 and the handle is displaced to -0.04, while in the target the arm slides past it. I'll check this in all 20 episodes: where the grip site is relative to the handle when the first divergence occurs, and how big the finger opening is. If the divergences cluster around one geometric configuration, that identifies the contact that changed.

```python
np.set_printoptions(linewidth=220, precision=4, suppress=True)
for e in [0,5,7]:
    print('ep',e)
    for t in range(14,26):
        print(t, 'TR h2e', O_tr[e,t,10:13], 'h=%.4f'%O_tr[e,t,13], 'hg=%.4f'%O_tr[e,t,6], 'grip %.3f'%O_tr[e,t,60], 'a7=%.2f'%A_tr[e,t,7],
              '| TG h2e', O_tg[e,t,10:13], 'h=%.4f'%O_tg[e,t,13], 'hg=%.4f'%O_tg[e,t,6], 'grip %.3f'%O_tg[e,t,60])
print('ep t0  d   h2e  grip  handle_tr success_tg')
for e in range(20):
    jd = np.abs(O_tg[e]-O_tr[e]).max(1)
    t0 = int(np.argmax(jd>1e-6))
    print(e, t0, '%.3f'%np.linalg.norm(O_tr[e,t0,10:13]), O_tr[e,t0,10:13], '%.3f'%O_tr[e,t0,60], '%.4f'%O_tr[e,t0,13], tg['success'][e])
```