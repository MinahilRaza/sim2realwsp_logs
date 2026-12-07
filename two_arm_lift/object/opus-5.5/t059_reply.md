HYPOTHESIS: The target pot is ~20% larger (bar/rim 2.8 cm higher, wall 1.4 cm further out relative to the robots). The policy approaches with a mostly feedforward, phase-driven trajectory that does not read handle height, so it often wedges on the bar/rim and never closes. Separately, its hold height is set in the robot's own frame, which leaves the larger pot's bottom only ~11.5 cm up (marginal; seed 11 failed at 9.7 cm).

Run 58 shows that simple output reshaping does not reliably fix the approach in the surrogate. Doubling the horizontal command makes robot0 end further inward; only slowing descent combined with doubling out motion when far helps, and modestly (ok-share 0.29/0.39 vs 0.04/0.14). The closed-loop interactions are too entangled for a clean output-gain fix. I will therefore first secure the second failure mode, which looks cleaner, and then return to the jam (prevention or escape).

For the hold phase, I will measure the local vertical-command sensitivity during steady holding in training (both grasped, success, t ≥ 150) to:
- the perceived robot height (joints + eef),
- the perceived pot height (pot_pos),
- the perceived handle height (handle_xpos + g2h),
- the whole scene moved up together.

If the hold is a set-point regulated through one of these (negative gain), translating that perception down by ~2.8 cm raises the hold by the same amount, a principled "what it reads" fix.

```python
def scene_pert(O, kind, dz):
    O = O.copy(); d = np.zeros((len(O),3)); d[:, 2] = dz
    if kind in ('robots', 'scene'):
        for r in (0,1):
            q = O[:, cs[r][0]]; J = jac6(q, r)
            dq = np.einsum('nij,nj->ni', np.linalg.pinv(J), np.concatenate([d, np.zeros_like(d)],1))
            O = set_q(O, r, q+dq); O[:, cs[r][3]] += d
            if kind == 'robots': O[:, sl('gripper%d_to_handle%d'%(r,r))] -= d
    if kind in ('pot', 'scene'):
        O[:, 0:3] += d
    if kind in ('handles', 'scene'):
        for r in (0,1):
            O[:, sl('handle%d_xpos'%r)] += d
            if kind == 'handles': O[:, sl('gripper%d_to_handle%d'%(r,r))] += d
    if kind == 'scene':
        pass  # g2h unchanged when everything moves together
    if kind == 'potonly': O[:, 0:3] += d
    return O
mh = Ptr[:, 150:, 2] & Ptr[:, 150:, 3] & Ptr[:, 150:, 5]
Oh = Otr[:, 150:][mh]; Oh = Oh[rng.choice(len(Oh), 1500, replace=False)]
mh2 = Ptg[:, 150:, 2] & Ptg[:, 150:, 3] & Ptg[:, 150:, 5]; Oh_tg = Otg[:, 150:][mh2]
def vz_both(W, O):
    out = []
    for r in (0,1):
        v, g = cmdv(W, O, r); out.append(v[:, 2])
    return np.stack(out, 1)
for name, O in [('TRAIN hold', Oh), ('TARGET hold', Oh_tg)]:
    base = vz_both(Wo, O)
    print(f"{name}: n={len(O)}, mean commanded v_up (mm/step) r0 {base[:,0].mean()*1000:.2f} r1 {base[:,1].mean()*1000:.2f}")
    for kind in ['robots', 'potonly', 'handles', 'scene']:
        vp = vz_both(Wo, scene_pert(O, kind, 0.01)); vm = vz_both(Wo, scene_pert(O, kind, -0.01))
        g = (vp - vm)/0.02
        print(f"   d v_up / d z [{kind:8s}]  r0 {np.median(g[:,0]):7.3f}  r1 {np.median(g[:,1]):7.3f}   (per m; negative = restoring)")
```