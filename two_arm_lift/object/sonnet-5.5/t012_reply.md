HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). While the open gripper moves outward over the bar, its outer finger lands on the top of the now-higher bar (eef about 4-5 cm inboard, 2 cm above the bar centre) and stalls. The policy's descent is essentially feedforward, insensitive to handle height in both handle and proprioceptive inputs.

Shifting the robot's perceived height by 2.8 cm (exact virtual joint configuration, Δq ≈ 0.09 rad on joint 2 and 0.07 on joint 6, fairly constant across states) does not produce a compensating upward command. It changes z by only -1 to -5 mm and mostly changes lateral commands. So the network is not a height-feedback controller, and a pure proprioceptive "recalibration" bias would not lift the path. The vertical command looks largely phase-driven.

Next I'll map how cmd z depends on g2h z over a range (-6 to +6 cm), both at training approach states and at stalled target states. This shows whether any operating range has meaningful vertical feedback. I'll also print the training cmd z / eef z / g2h profile over time to see what ends the descent. If the response curve is flat, the fix must target the units that carry the descent drive (phase) rather than the inputs.

```python
# response of cmd z to g2h z, approach states (train steps 10-25) and stalled target states (failing eps steps 40-150)
St = O_tr[:,10:25:2].reshape(-1,119)
fail_e=[e for e in range(20) if not tg['success'][e]]
Ss = O_tg[fail_e][:,40:150:5].reshape(-1,119)
for nm,SS in [('train approach',St),('target stall',Ss)]:
    for r in (0,1):
        gi = 15 if r==0 else 18
        row=[]
        for dz in [-0.06,-0.03,-0.015,0,0.015,0.03,0.06]:
            m=SS.copy(); m[:,gi]+=dz
            a=policy_act(W,m); c=cmd_disp(m,a,r)
            row.append(f'{dz:+.3f}:{c[:,2].mean()*1000:+.1f}/{a[:,7+8*r].mean():+.2f}')
        print(nm,'r',r,'g2hz shift: cmd_z(mm)/grip ->',' '.join(row))
# time profile in a training episode
e=9
c0=cmd_disp(O_tr[e],A_tr[e],0)
for t in range(0,70,4):
    print(t,'eefz',O_tr[e,t,56].round(3),'g2hz',O_tr[e,t,15].round(3),'g2hy',O_tr[e,t,14].round(3),'cmdz',(c0[t,2]*1000).round(1),'cmdy',(c0[t,1]*1000).round(1),'grip',A_tr[e,t,7].round(2))
```