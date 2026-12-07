HYPOTHESIS: The target gripper's command ramp is ~3x slower (same ~2-step tracking lag, terminal finger speed 0.021 vs ~0.065 m/s), so contact takes 3x longer. The policy decides to lift/carry from finger width and velocity patterns that, under the slow ramp, look "nearly done" (or are out of distribution) long before contact. It then carries away early or dithers the gripper command.

Training seed 3 shows the same arm oscillation during closing, but the fingers close at -0.12 m/s width and reach a firm squeeze (0.0435) in ~8 steps, and the lift starts only after contact. Target seed 3 closes at -0.041 m/s, touches the carton at ~0.058 and then the gripper command dithers, so it never squeezes. The step-1 velocity rise has the same time constant (~2 steps) in both environments and only the plateau differs, so I model the change as a slower command ramp with unchanged finger actuator strength. Next I'll map how the policy's intended lift (dz) and carry (dy) depend on finger width and velocity. I'll sweep the gripper inputs at a recorded target pre-contact state (seed 0, step 80) and a training pre-contact state. If carry intent is high at target-like (w=0.066, v=-0.02 per finger) but low at training-like (w=0.066, v=-0.06), velocity is the misread cue, and rescaling the velocity input is a principled fix.

```python
def intent_of(obs_batch, Wt=None):
    Wt = W if Wt is None else Wt
    a = policy_act(Wt, obs_batch)
    J = jac_batch(obs_batch[:,14:21])
    dx = np.einsum('nij,nj->ni', J, 0.05*a[:,:7])
    return dx*1000, a[:,7]
def sweep(o):
    ws=[0.078,0.07,0.066,0.06,0.055,0.05,0.046]; vs=[0.0,-0.01,-0.02,-0.03,-0.04,-0.06]
    out_dy=np.zeros((len(ws),len(vs))); out_dz=np.zeros_like(out_dy); out_a7=np.zeros_like(out_dy)
    for i,w in enumerate(ws):
        for j,v in enumerate(vs):
            oo=o.copy(); oo[60]=w/2; oo[61]=-w/2; oo[62]=v; oo[63]=-v
            d,a7=intent_of(oo[None]); out_dy[i,j]=d[0,1]; out_dz[i,j]=d[0,2]; out_a7[i,j]=a7[0]
    print('rows w',ws,'cols per-finger v',vs)
    print('dy\n',out_dy.round(0)); print('dz\n',out_dz.round(0)); print('a7\n',out_a7.round(2))
print('TARGET seed0 t=80'); sweep(O_tg[0,80])
print('TARGET seed0 t=77'); sweep(O_tg[0,77])
print('TRAIN seed0 t=78'); sweep(Otr[0,78])
```