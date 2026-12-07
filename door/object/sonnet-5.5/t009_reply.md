Episodes diverge at different times, always first in `joint_acc`. The action at the preceding step is identical, so the same action gets a different physical response. Episodes 0, 5 and 7 diverge early (t=17-19) with the grip site still about 0.11 m from the handle. In training episode 0 the handle is knocked to -0.04 at t≈19-21 and the arm stalls, while in the target the arm slides on to 0.03 m with the handle untouched. So there is some contact event at t≈19 in training that happens differently in the target. I'll examine the geometry at those moments: the handle-to-eef vector, the eef velocity, and the finger opening. I'll also check whether the divergence times line up with the grip-site distance.

```python
np.set_printoptions(linewidth=220, precision=4, suppress=True)
for e in [0,5,7]:
    print('ep',e)
    for t in range(14,26):
        print(t, 'TR h2e', O_tr[e,t,10:13], 'h=%.4f'%O_tr[e,t,13], 'hg=%.4f'%O_tr[e,t,6], 'grip %.3f'%O_tr[e,t,60], 'a7=%.2f'%A_tr[e,t,7],
              '| TG h2e', O_tg[e,t,10:13], 'h=%.4f'%O_tg[e,t,13], 'hg=%.4f'%O_tg[e,t,6], 'grip %.3f'%O_tg[e,t,60])
# all 20 eps: t0, d at t0, handle_to_eef at t0, grip at t0
print('ep t0  d   h2e  grip  hdl_tr')
for e in range(20):
    jd = np.abs(O_tg[e]-O_tr[e]).max(1)
    t0 = int(np.argmax(jd>1e-6))
    print(e, t0, '%.3f'%np.linalg.norm(O_tr[e,t0,10:13]), O_tr[e,t0,10:13], '%.3f'%O_tr[e,t0,60], '%.4f'%O_tr[e,t0,13], tg['success'][e])
```