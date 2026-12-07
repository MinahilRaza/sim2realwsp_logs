HYPOTHESIS: The target cube is about 3× heavier. The policy's lift/hold commands carry payload compensation sized for the light cube, so marginal lifts stall and holds sag; heavier cubes also rotate out of off-centre grasps more often, and the policy recovers from that only fragilely.

Two independent estimates of the missing compensation agree. The measured median (target − training) hold action over 14 normal matched pairs commands +1.75 mm/step forward and +1.70 mm/step up. The mass-ratio model ((2.93 − 1) × training hold action) gives +1.52 / +1.74 mm/step. Both put the load on the three pitch joints j1, j3, j5 (−0.046, +0.027, +0.022), the joints with horizontal axes in this pose that carry gravity torque; the other joints are zero within their standard errors. Unit 191 ("gripper closed") is at −1.00 (median) in reach and +0.97…+0.99 whenever the gripper is closed, so the gate g = (h191+1)/2 is a clean 0/1 switch. Before saving, I will construct Fix A in memory (W2[:,191] += Δa/2, b2 += Δa/2 on j1/j3/j5) and run an offline check over every recorded state. The prediction: unchanged actions in reach and open-gripper phases (|Δa| ≈ 0), and a mean shift ≈ Δa when closed, reduced where the chattering actions already hit the ±1 clip. Large changes in reach, or a heavily clipped hold shift, would mean I need to adjust the design.

```python
dff = np.zeros(8); dff[[1,3,5]] = dff_med[[1,3,5]]
def make_fixA(Wd, dff, unit=191, low=-1.0):
    W=dict((k,v.copy()) for k,v in Wd.items())
    span = 1.0-low
    W['W2'][:,unit] += dff/span
    W['b2'] += -dff*low/span
    return W
Wor = {k: load_original(k) for k in NAMES}
WA = make_fixA(Wor, dff)
def phase_eval(Wn, label):
    for nm,O in [('train',Otr),('target',Otg)]:
        X,P,ep,tt=phases(O); a0=policy_act(Wor,X); a1=policy_act(Wn,X); da=a1-a0
        print(label, nm)
        for k,m in P.items():
            print(f"   {k:26s} mean da j1 {da[m,1].mean():+.4f} j3 {da[m,3].mean():+.4f} j5 {da[m,5].mean():+.4f} | duz {uz(a1[m]).mean()*1e3-uz(a0[m]).mean()*1e3:+.3f} mm/step | max|da| {np.abs(da[m]).max():.3f} | a7 change {np.abs(da[m,7]).max():.1e}")
phase_eval(WA,'FixA')
print('dff', dff.round(4), 'ideal duz %.3f'%(uz(dff[None])[0]*1e3))
```