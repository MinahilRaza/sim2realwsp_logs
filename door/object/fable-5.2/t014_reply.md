HYPOTHESIS: In the target environment the handle lever is shorter (it ends about 2 cm before the handle site, roughly 0.105 m long instead of 0.15 m), while handle_pos still reports the old site 0.125 m from the axis; the policy therefore aims its palm at empty space beyond the lever tip, catches only the tip, and slides off before the latch releases.

Run 13 is decisive on geometry. In training, the hand model carves only 0-15% of any cross-section of the nominal lever (model error). In target, every cross-section from 15 mm inboard of the site out to the nominal tip is 100% carved, with a sharp transition at about -18 to -21 mm, so the target lever ends about 20 mm before the handle site. Inboard of that there is some extra carving (20-26% against 10-15%), so I will print the cross-section maps to see whether the lever is also thinner. Then I will record the diagnosis in the notes and start on the network side: how the actions respond when the door-related inputs (handle_pos, handle_to_eef_pos, door_pos, door_to_eef_pos) are shifted along the lever direction on recorded training states. That tells me which input pathway the policy uses to place its hand, which is what an input-side correction must act on.

```python
# cross-section maps (y across = door normal, z down the rows) at a few x slices
def xsec(C, x0):
    ix = int(np.argmin(np.abs(gx - x0)))
    return C[ix]
for x0 in (-0.09, -0.045, -0.03, -0.021, -0.012):
    print(f'\nx = {x0*1000:.0f} mm : rows z from +33mm (top) to -33mm; cols y from -27mm (robot side) to +27mm (door side).  train | target   (#=carved, .=free, lever nominal: |y|<15,|z|<20)')
    a = xsec(C_tr, x0); b = xsec(C_tg, x0)
    for iz in range(len(gz) - 1, -1, -1):
        la = ''.join('#' if a[iy, iz] else '.' for iy in range(len(gy)))
        lb = ''.join('#' if b[iy, iz] else '.' for iy in range(len(gy)))
        mark = '<' if abs(gz[iz]) < 0.02 else ' '
        print(f'{gz[iz]*1000:6.0f} {la}   {lb} {mark}')

open('/work/notes.md', 'a').write('''
## Geometry diagnosis (runs 9-13)
- Hand model (palm box x+-0.0316,y+-0.102,z 0.035..0.066; fingers) validated on train: no penetration of nominal lever before contact in 100 eps.
- Voxel carving in handle frame: target hand sweeps 100% of nominal lever cross-section for x > -15 mm (rel. to handle site), transition at -18..-21 mm; train carves <15%.
  => TARGET LEVER IS SHORTER: tip ~20 mm before the handle site (nominal tip is +25 mm beyond it): ~45 mm shorter (0.105 vs 0.15 m). handle_pos site unchanged (0.125 from axis).
- Policy aims palm at site (eef x in handle frame -13..+30 mm) -> in target only catches lever tip, slides off at q~0.8-1.0, handle springs back.
- Idea for fix: input-side edit so network sees a virtual handle site shifted ~45 mm toward the latch axis along the lever:
  V = S - lam*(S - P), P = D + R(psi)*(-0.175,-0.10,-0.025), lam = 0.045/0.125 = 0.36; z-part exact linear, xy needs linearised door yaw.
''')
```