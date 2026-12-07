HYPOTHESIS: Arm dynamics are unchanged in free motion. The difference appears only when the cube is held, consistent with a heavier cube and/or lower friction, so the cube slips/tilts in the fingers and drags the arm down.

The free-motion joint-response model is identical in both environments: same action gain 0.0025 rad/step per unit action, same velocity term, R² ≈ 1. The arm controller is therefore unchanged. During holding the target shows extra constant drift on joints 1 and 3 (offsets +0.00012 vs +0.00006 and -0.00008 vs -0.00002 rad/step), as if an extra downward load acts on the arm. Next I will measure the cube's behaviour inside the grasp. Relative slip is the rate of change of eef z minus cube z while held. Tilt is the cube's rotation away from upright, taken from the quaternion. I will also measure how fast the cube falls when released, as a mass-independent friction check. Slip with no tilt would point to friction/mass vs grip force. Tilt (pivoting) would also explain the wider grip width.

```python
def tilt(q):  # quat x,y,z,w -> angle between cube z-axis and world z
    x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    zz = 1-2*(x*x+y*y)
    return np.degrees(np.arccos(np.clip(zz,-1,1)))
for i in range(20):
    for O,nm in [(Otr,'tr'),(Otg,'tg')]:
        cz=O[i,:,2]; ez=O[i,:,47]; off=ez-cz; tl=tilt(O[i,:,3:7]); w=O[i,:,56]-O[i,:,57]
        held = np.where((cz>0.83))[0]
        if len(held)<5: 
            print(i,nm,'never held high; max tilt', tl.max().round(1), 'max cz', cz.max().round(3)); continue
        h0,h1=held[0],held[-1]
        print(i,nm,f"held {h0}-{h1} n={len(held)} off start {off[h0]:+.4f} end {off[h1]:+.4f} tilt start {tl[h0]:.1f} mid {tl[(h0+h1)//2]:.1f} end {tl[h1]:.1f} maxtilt {tl.max():.1f} w {w[h0]:.4f}->{w[h1]:.4f}")
```