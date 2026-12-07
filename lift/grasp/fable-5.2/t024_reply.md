HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy holds the gripper on a lateral path that is a compromise between the cube and a preferred arm position (stiffly: about 0.75 mm per step of correction per mm of deviation), so it arrives with the cube systematically on the +y side of the grip (about 2 to 16 mm depending on the cube's y); a finger then lands on or beside cubes on the far side, which only the light cube forgives.

The probe shows the lateral behaviour is a stiff servo around a set point that is not the cube: at recorded approach states the net lateral drive is zero with g2c y averaging +9.7 mm, moving the gripper 4 mm towards the cube produces a drive of -3 mm per step back away from it, and both the cube-relative reading (g2c y: +2.0 mm per step for 5 mm) and the absolute arm position (gripper and cube moved together: +1.6 mm per step for 5 mm) contribute. So raising the gain on g2c y would only partly shrink the error and would stiffen an already stiff loop, whereas the arrival error looks like a one-sided calibration offset that could be corrected by shifting where the policy believes the cube is in y. Before choosing, I need the calibration itself: I will regress the lateral and forward offsets at arrival, at closing and at lift-off on the cube's own position over all 100 training episodes, with residual scatter, and check the same relation in the 20 target episodes up to contact. A tight one-sided relation in y (always positive, a few mm of scatter) would justify a fixed shift of the cube-y reading; I will then test its side effects in the grasp and hold phases with forward passes.

```python
cy = To[:, 0, 1]; cx = To[:, 0, 0]
def fit_report(name, yv, xv, label):
    c = np.polyfit(xv, yv, 1)
    r = yv - np.polyval(c, xv)
    print(f' {name:44s} = {c[0]:+.3f} * {label} {c[1]*1000:+6.2f} mm ; residual sd {r.std()*1000:.2f} mm ; range of fit over +-30 mm: [{(c[1]-0.03*abs(c[0]))*1000:+.1f}, {(c[1]+0.03*abs(c[0]))*1000:+.1f}] mm ; corr {np.corrcoef(xv, yv)[0,1]:+.2f}')
    return c

print('cube y range (train): %.1f .. %.1f mm; cube x range %.1f .. %.1f mm; initial eef y mean %.1f sd %.1f mm, eef x mean %.1f sd %.1f' % (cy.min()*1000, cy.max()*1000, cx.min()*1000, cx.max()*1000, To[:, 0, 46].mean()*1000, To[:, 0, 46].std()*1000, To[:, 0, 45].mean()*1000, To[:, 0, 45].std()*1000))
c_arr = fit_report('g2c y at arrival (g2c z = -32 mm)', pT.gy.values, cy, 'cube y')
# at start of closing: first step in approach where u starts a sustained rise (a7>0 for 3 consecutive steps) 
def close_time(A, e):
    a = A[e, :, 7] > 0
    for t in range(40, 497):
        if a[t] and a[t+1] and a[t+2]:
            return t
    return -1
tc = np.array([close_time(Ta, e) for e in range(100)])
gy_close = np.array([To[e, tc[e], 8] for e in range(100)]); gx_close = np.array([To[e, tc[e], 7] for e in range(100)]); gz_close = np.array([To[e, tc[e], 9] for e in range(100)])
print(' closing starts at step: mean %.1f sd %.1f ; g2c z at closing mean %.1f mm sd %.1f' % (tc.mean(), tc.std(), gz_close.mean()*1000, gz_close.std()*1000))
c_cl = fit_report('g2c y at start of closing', gy_close, cy, 'cube y')
first = aT.groupby('ep').first()
fit_report('g2c y at first lift-off', first.gy.values, cy[first.index], 'cube y')
print()
fit_report('g2c x at arrival', pT.gx.values, cx, 'cube x')
fit_report('g2c x at start of closing', gx_close, cx, 'cube x')
c_lx = fit_report('g2c x at first lift-off', first.gx.values, cx[first.index], 'cube x')
fit_report('g2c x at first lift-off vs cube y', first.gx.values, cy[first.index], 'cube y')

# target episodes: same relation up to contact
print('\ntarget: arrival g2c y minus training fit (mm):', np.round((pG.gy.values - np.polyval(c_arr, Go[:, 0, 1])) * 1000, 1))
# eef y at arrival vs cube y
c_e = np.polyfit(cy, To[np.arange(100), pT.t.values, 46], 1)
print('gripper y at arrival = %.3f * cube y %+.2f mm' % (c_e[0], c_e[1] * 1000))
# where does a held cube drift laterally in training? cube y at step 499 for continuously held episodes
held_all = [(e, To[e, 150, 1], To[e, 499, 1]) for e in range(100) if (To[e, 150:, 2] > 0.84).all()]
ha = np.array(held_all)
print('held cube y at step 150: mean %.1f mm sd %.1f ; at step 499: mean %.1f mm sd %.1f (n=%d)' % (ha[:, 1].mean()*1000, ha[:, 1].std()*1000, ha[:, 2].mean()*1000, ha[:, 2].std()*1000, len(ha)))
```