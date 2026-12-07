HYPOTHESIS: The target handle_pos sensor has a constant +1.0 cm world-x bias plus about 3 mm white noise per axis. The policy's approach is driven by the observed handle_to_eef, so the gripper's path is shifted by about 1 cm and jittered. More episodes then fall into a stall attractor about 4 cm short of the handle in −y, a mode that also causes the rare training failures (train ep 9).

The stall states are revealing. Failing target episodes (5, 7, 9, 11, 19, plus 12 and the slow 0, 8, 16) sit at a true eef-to-handle error of about (+0.013, −0.042, +0.005) m. That is almost exactly where the training failure ep 9 stalled (0.008, −0.043, 0.014). So the failure is a pre-existing attractor that the perturbed observations make more likely; it's not a new behaviour. My t_turn criterion was triggered by small bumps, so the table above mixes phases. Next I'll print matched train and target time series of the true error (true handle minus eef, valid before the handle turns), the observed error, the handle angle and the gripper action. That shows where the trajectories diverge and what the policy does in the stall: is it pushing against something (eef velocity ≈ 0 with non-zero actions), or does its output settle near zero? If the stall shows near-zero actions at an observed error that the policy treats as "close enough", the attractor is a policy fixed point, and the bias/noise moves the system into its basin.

```python
def show(i, o, label, ts=range(0,130,6)):
    print(f'--- {label} ep{i}')
    for t in ts:
        te = true_h[i]-o[i,t,49:52]; ob=o[i,t,10:13]
        a = (tr if o is o_tr else tg)['actions'][i,t]
        print(t, 'true', te.round(3), 'obs', ob.round(3), 'hq %.2f'%o[i,t,13], 'hg %.3f'%o[i,t,6], 'grip %.3f'%o[i,t,60], 'a', a.round(2))
show(5, o_tr, 'train'); show(5, o_tg, 'target')
```