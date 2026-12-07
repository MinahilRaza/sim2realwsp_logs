HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; mass ~unchanged). The policy's feedforward shoulder-driven approach, stopped only by contact, brings the open gripper down onto the taller pot structure before it is over its grasp corner. The lift also stops at about the training absolute height, leaving the bottom marginal.

Slowing the shoulder (row scaling 0.2–0.3) raises the target approach (robot0 at step 20: +2.5 cm instead of +1.2 above the handle). It also slows the outward progress (out −4.6 vs −3.9 cm), so rim clearance improves only from 1.4 to ~2.5 cm, against 4.5 cm for training starts. It also costs 2–5 mm/step of upward holding command. That is too weak and has side effects, so before investing in any approach-path fix I want to be sure of the contact geometry. I'll trace two jammed target episodes (seeds 9 and 0, robot0) step by step: site and both finger-pad positions in the pot frame, finger opening, commanded versus actual Cartesian motion, and pot motion, from step 10 to 40. That pins down exactly which feature the fingers stop on (rim top, wall inside, side bar or outer bar) and when.

```python
for e_seed in [9, 0, 7]:
    e = int(np.where(tseeds==e_seed)[0][0])
    O_ = To[e:e+1]; A_e = Ta[e:e+1]
    pads = pads_potframe(O_, 0)[0]*100; site = pot_frame(O_, 0)[0]*100
    c, a_ = cmd_and_actual(O_, A_e, 0, 0, 60)
    print(f'seed {e_seed} robot0: step | site (out,lat,up) | pad0 | pad1 | open(cm) | cmd mm | actual mm | grip a')
    for s in [10,14,16,18,20,22,24,27,30,35,40]:
        print(f'  {s:3d} {site[s].round(1)} {pads[s,0].round(1)} {pads[s,1].round(1)} {(O_[0,s,65:67]*100).round(1)} {(c[0,s]*1000).round(0)} {(a_[0,s]*1000).round(1)} {A_e[0,s,7]:.2f}')
```