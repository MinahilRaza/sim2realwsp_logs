HYPOTHESIS: the policy's gripper decision is sticky once the fingers are closed (in the ep15 deadlock even a virtual 3× distance barely flips it), and the arm action in awkward grasp states is a dithering oscillation driven by velocity/acceleration inputs; the target's stiff contacts make these states persistent, hence deadlocks.

The counterfactuals show that symmetrising the finger readings does not convert ep6 into a lift (so asymmetry is not the inhibitor), that the arm action in these states is a large chattering command whose average is ~0 (dithering), and that in the ep15 deadlock the gripper opens only if the cube is virtually >15 cm away, whereas training re-opens occurred at d ≈ 6–8 cm with the eef at z ≈ 0.89. I will now map the training policy's re-open rule empirically: P(a_grip>0) over 2D bins of (d, eef z) and of (d, eef z − cube z) for closed-finger states with the cube on the table, and compare with the location of the target deadlock states, to see which variable (height above cube, horizontal offset, distance) the policy actually uses to decide to re-open, and so which input pathway needs re-weighting.

```python
m = ontable & closed
dz_tr = Otr[:,47]-Otr[:,2]
def table2d(xv, yv, xb, yb, mask, label):
    print(label)
    hdr = '          '+' '.join([f'[{a:.2f},{b:.2f})' for a,b in zip(yb[:-1],yb[1:])]); print(hdr)
    for lo,hi in zip(xb[:-1],xb[1:]):
        row=[]
        for ylo,yhi in zip(yb[:-1],yb[1:]):
            mm = mask & (xv>=lo)&(xv<hi)&(yv>=ylo)&(yv<yhi)
            row.append(f'{(Atr[mm,7]>0).mean():.2f}({mm.sum():4d})' if mm.sum()>=5 else '    -       ')
        print(f'd[{lo:.3f},{hi:.3f})', ' '.join(row))
table2d(d_tr, Otr[:,47], np.array([0,0.02,0.03,0.04,0.05,0.06,0.08,0.1,0.15]), np.array([0.80,0.83,0.85,0.87,0.89,0.91,0.95,1.1]), m, 'P(close | closed fingers, cube on table) rows=d, cols=eef z')
table2d(d_tr, dz_tr, np.array([0,0.02,0.03,0.04,0.05,0.06,0.08,0.1,0.15]), np.array([-0.02,0.0,0.01,0.02,0.03,0.04,0.06,0.08,0.3]), m, 'rows=d, cols=eef_z - cube_z')
for i,t in [(15,300),(16,250),(18,250)]:
    o=otg[i,t]; print(f'target ep{i} t={t}: d={np.linalg.norm(o[7:10]):.3f} eef z={o[47]:.3f} eef-cube z={o[47]-o[2]:.3f} sep={o[56]-o[57]:.4f}')
```