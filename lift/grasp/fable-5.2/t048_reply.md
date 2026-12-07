HYPOTHESIS: the cube is about three times heavier in the target environment (hold-load ratios of 2.9, 3.3 and 2.4 on joints 1, 3 and 5); the direct arm sag is only about 2–4 mm because the policy's height feedback is stiff, so the failures come mainly from secondary effects of the weight – in-hand rotation of the cube, and sloppy grasps that no longer shake loose.

The equilibrium model reproduces both environments. The training holds sit where the vertical drive is +0.024 (training load 0.020), and the target holds where it is +0.054 (target load 0.058). The drive slope is about 0.02 per mm, so the extra weight alone explains only about 2 mm of sag. The episode 6 stall is a real equilibrium of the policy: drive +0.059 at the recorded height, never above 0.066, and turning negative 20 mm higher, so that grasp is marginal even with a training-weight cube. In the jams the policy is pushing down (drive -0.07 and -0.15), not trying to lift. The remaining puzzle is the slow droop of normal target holds (episode 1 falls from 57 to 43 mm), which is far more than the load sag. The heavy cube rotates in the fingers (tilt up to 17° against 5° in training), so I suspect the tilt reading or the cube's in-hand offset moves the policy's height set-point. I will measure the equilibrium height of late target hold states with the tilt reading scaled (x1, x0.5, x0) and, separately, with the in-hand vertical offset reset. If the tilt reading drives the droop, removing it should raise the equilibrium by roughly the observed 10 mm; if not, the droop is physical slip and needs a different remedy.

```python
print('normalisation of cube_quat x,y,z,w: mean', NORM['obs_mean'][3:7].round(4), 'sd', np.sqrt(NORM['obs_var'][3:7] + NORM['epsilon']).round(4), 'clip', NORM['clip_obs'])
print('normalisation of cube z, g2c z, eef z: mean', NORM['obs_mean'][[2, 9, 47]].round(4), 'sd', np.sqrt(NORM['obs_var'][[2, 9, 47]] + NORM['epsilon']).round(4))

def with_tilt_scale(W, s):
    W2_ = {k: v.copy() for k, v in W.items()}
    W2_['W0'][:, 3:5] *= s
    return W2_

def equilibrium(Wx, O, load, shifts=np.arange(-30, 31, 5)):
    """height shift (mm) at which the mean vertical drive equals the load (drive decreasing with height)."""
    v = []
    for s in shifts:
        Os, _ = shift_states(O, s / 1000, iters=3)
        v.append(vdrive(Wx, Os)[0].mean())
    v = np.array(v)
    # last crossing from above
    eq = np.nan
    for k in range(len(shifts) - 1):
        if v[k] >= load and v[k + 1] < load:
            eq = shifts[k] + (v[k] - load) / (v[k] - v[k + 1]) * (shifts[k + 1] - shifts[k])
    return eq, v

LOAD_TR, LOAD_TG = 0.020, 0.058
sets = {
    'target ep1 t=120-160': Go[1, 120:160:2], 'target ep1 t=440-499': Go[1, 440:499:2],
    'target ep2 t=120-160': Go[2, 120:160:2], 'target ep2 t=440-499': Go[2, 440:499:2],
    'target ep9 t=440-499': Go[9, 440:499:2],
    'train  ep1 t=440-499': To[1, 440:499:2],
}
for nm, O in sets.items():
    load = LOAD_TR if nm.startswith('train') else LOAD_TG
    out = []
    for s in (1.0, 0.5, 0.0):
        eq, v = equilibrium(with_tilt_scale(W, s), O, load)
        out.append(f'tilt x{s}: eq shift {eq:+6.1f} mm (drive at 0: {v[6]:+.3f})')
    print(f'{nm}: cube z {(O[:,2].mean()-0.8)*1000:5.1f}, tilt {tilt_deg(O).mean():4.1f} deg, g2c z {O[:,9].mean()*1000:+5.1f} | ' + ' | '.join(out))

# what moves the set-point? counterfactual on late target ep1 states: replace one group of readings by the early-hold value
late = Go[1, 440:499:2].copy(); early = Go[1, 120:160:2]
def variant(name):
    O = late.copy()
    if name == 'tilt->early':   O[:, 3:7] = early[:, 3:7].mean(0)
    if name == 'g2c->early':    O[:, 7:10] = early[:, 7:10].mean(0); O[:, 0:3] = O[:, 45:48] + O[:, 7:10]
    if name == 'opening->early': O[:, 56:58] = early[:, 56:58].mean(0)
    if name == 'vel/acc->0':    O[:, 31:45] = 0; O[:, 58:60] = 0
    return O
for name in ('none', 'tilt->early', 'g2c->early', 'opening->early', 'vel/acc->0'):
    eq, v = equilibrium(W, variant(name), LOAD_TG)
    print(f'  late ep1 with {name:15s}: equilibrium shift {eq:+6.1f} mm, drive at recorded height {v[6]:+.3f}')
```