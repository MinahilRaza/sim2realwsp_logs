HYPOTHESIS: the cube is about three times heavier in the target environment; direct arm sag is small (about 2–4 mm), and the failures come from secondary effects of the weight (in-hand slip and rotation, and sloppy grasps that no longer shake loose) – the last test of what moves the hold set-point was invalid because of a sampling artefact.

The drives at the recorded height came out at -0.28 to -0.55 for windows in which the arm is actually stationary, which cannot be right. I sampled every second step, and the policy jitters with a short period (setting velocity and acceleration to zero changed the drive from -0.55 to -0.16), so the samples caught one phase of the oscillation. The earlier group results used random samples or every third step and were self-consistent. I will redo the set-point analysis with every step in each window, and first check the jitter period directly from the autocorrelation of the arm actions. Then I will repeat the counterfactuals on late target hold states: tilt reading scaled, in-hand offset reset to its early value, and opening reset. The reading that moves the equilibrium height by roughly the observed droop is the one responsible; if none does, the droop is physical.

```python
# jitter period: autocorrelation of arm actions in steady holds
a_h = Ga[1, 200:499, :7] - Ga[1, 200:499, :7].mean(0)
ac = [np.mean([np.corrcoef(a_h[:-k, j], a_h[k:, j])[0, 1] for j in (1, 3, 5)]) for k in range(1, 9)]
print('autocorrelation of a1,a3,a5 at lags 1..8 (target ep1 hold):', np.round(ac, 2))
a_h = Ta[1, 200:499, :7] - Ta[1, 200:499, :7].mean(0)
ac = [np.mean([np.corrcoef(a_h[:-k, j], a_h[k:, j])[0, 1] for j in (1, 3, 5)]) for k in range(1, 9)]
print('autocorrelation of a1,a3,a5 at lags 1..8 (train ep1 hold): ', np.round(ac, 2))

SH = np.arange(-30, 31, 5)
def eq_report(nm, O, load, Wx=None):
    eq, v = equilibrium(W if Wx is None else Wx, O, load, SH)
    return eq, v[6]

sets = {
    'target ep1 t=120-180': Go[1, 120:180], 'target ep1 t=300-360': Go[1, 300:360], 'target ep1 t=439-499': Go[1, 439:499],
    'target ep2 t=120-180': Go[2, 120:180], 'target ep2 t=439-499': Go[2, 439:499],
    'target ep9 t=439-499': Go[9, 439:499],
    'train  ep1 t=120-180': To[1, 120:180], 'train  ep1 t=439-499': To[1, 439:499],
    'train  ep2 t=439-499': To[2, 439:499],
}
for nm, O in sets.items():
    load = LOAD_TR if nm.startswith('train') else LOAD_TG
    res = [eq_report(nm, O, load, with_tilt_scale(W, s)) for s in (1.0, 0.0)]
    print(f'{nm}: cube z {(O[:,2].mean()-0.8)*1000:5.1f} eef z {(O[:,47].mean()-0.8)*1000:5.1f} tilt {tilt_deg(O).mean():4.1f} g2c (x,y,z) ({O[:,7].mean()*1000:+5.1f},{O[:,8].mean()*1000:+5.1f},{O[:,9].mean()*1000:+5.1f}) open {opening(O).mean():4.1f}'
          f' | drive@0 {res[0][1]:+.3f}, eq shift {res[0][0]:+5.1f} mm | tilt x0: drive@0 {res[1][1]:+.3f}, eq {res[1][0]:+5.1f}')

late = Go[1, 439:499].copy(); early = Go[1, 120:180]
def variant(name):
    O = late.copy()
    if name == 'tilt->early':    O[:, 3:7] = early[:, 3:7].mean(0)
    if name == 'g2c z->early':   O[:, 9] = early[:, 9].mean(0); O[:, 0:3] = O[:, 45:48] + O[:, 7:10]
    if name == 'g2c xy->early':  O[:, 7:9] = early[:, 7:9].mean(0); O[:, 0:3] = O[:, 45:48] + O[:, 7:10]
    if name == 'opening->early': O[:, 56:58] = early[:, 56:58].mean(0)
    return O
print('\nlate target ep1 states, one reading group reset to its early-hold mean:')
for name in ('none', 'tilt->early', 'g2c z->early', 'g2c xy->early', 'opening->early'):
    eq, v0 = eq_report(name, variant(name), LOAD_TG)
    print(f'  {name:15s}: equilibrium shift {eq:+6.1f} mm, drive at recorded height {v0:+.3f}')
```