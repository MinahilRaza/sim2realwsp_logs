HYPOTHESIS: The target cube is about 3x heavier. When the policy closes on a cube that is yawed relative to the fingers, a light cube may rotate into face-on alignment on the table but a heavy one may not, leaving diagonal edge grasps that drop under the 3x weight. The policy never aligns its wrist with the cube yaw.

The policy's wrist rotation during the approach is uncorrelated with the cube's yaw (corr 0.03, 0-5° of rotation in every episode), so grasp misalignment is set by the initial cube yaw. Bad outcomes (drops or no lift) rise steeply with misalignment. In training they are 5% at ≤15°, 0% at 15-30°, 30% at 30-38° and 58% at 38-46°. In the target they are 0% at ≤15° but 80% at 38-46°: ep0, ep8, ep16 and ep18 all have 39-44°, ep15 has 35°, and ep6 is the chaotic early-close case. I will now check whether the cube rotates toward alignment while the fingers close and lift, by comparing relative yaw at t = 0, at first contact, and at lift-off or after closing, for matched train and target pairs. If training cubes rotate toward face-on alignment during closing but target cubes rotate less, the heavier cube (more table friction) directly worsens grasp geometry. That would point to a fix that improves alignment, since grip force cannot be increased (it is already saturated).

```python
def relyaw_series(X):
    cy=np.degrees(yaw_of(X[:,3:7])); gy=np.degrees(yaw_of(X[:,48:52]))
    return ((cy-gy)+45)%90-45
print(" ep | rel0  | train: contact  +10   +25  lift | target: contact +10 +25 lift")
for i in range(20):
    s=f"{i:3d} | {relyaw_series(Otr[i])[0]:+6.1f} |"
    for O in (Otr,Otg):
        X=O[i]; r=relyaw_series(X); tk=first_grasp(O,i)
        tl=np.where(X[:,2]>0.83)[0]; tl=tl[0] if len(tl) else None
        s+=f" {r[tk]:+6.1f} {r[min(tk+10,499)]:+6.1f} {r[min(tk+25,499)]:+6.1f} {r[tl] if tl is not None else np.nan:+6.1f} |"
    print(s)
def shrink(O,E):
    out=[]
    for i in E:
        X=O[i]; r=relyaw_series(X); tk=first_grasp(O,i)
        if tk is None: continue
        out.append((abs(r[tk]), abs(r[min(tk+25,499)])))
    return np.array(out)
a_=shrink(Otr,range(100)); b_=shrink(Otg,range(20)); c_=shrink(Otr,range(20))
for nm,v in [('train100',a_),('train20',c_),('target20',b_)]:
    m=v[:,0]>25
    print(f"{nm}: |rel| contact->+25 for diag (>25deg) cases: mean {v[m,0].mean():.1f} -> {v[m,1].mean():.1f}  (n={m.sum()})")
```