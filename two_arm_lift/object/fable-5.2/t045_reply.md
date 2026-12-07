HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's timed, saturated shoulder descent then lands the open gripper on the rim or bar top before it is horizontally aligned and stalls there, and its absolute hold height leaves a thinner lift margin.

Run 44 identified the sets: OA is 1000 early misaligned states (100 training episodes x 10 early steps), OB has robot1 moved to its aligned twin, OBB both aligned, OH and OMH are the hovering (zero velocity) versions, and O_up / O_dn are OA raised 4 cm and lowered 3 cm. The aligned posture is not at zero offset: the grippers grasp at a handle-frame offset of about (-25, 18) mm for robot0 and (47, -22) mm for robot1. I will now build one alignment direction per robot as the class-mean difference of h1 between misaligned states and twins where only that robot is aligned. Each is orthogonalised against height, velocity, the other robot's alignment and the close / lift / hold phase means, so the shoulder edit reacts only to that robot's horizontal misalignment. The check is the distribution of the projection: about 1 on misaligned states at any height, about 0 on aligned twins, monotone in the alignment fraction, near 0 in recorded grasp, lift and hold steps, and high in the recorded target stall states. If the misaligned and aligned distributions overlap heavily, or the late-phase spread is large relative to the shoulder command, this approach is no better than the phase direction.

```python
Hf = lambda o, Wx=W_orig: policy_forward(Wx, np.asarray(o, dtype=np.float32).reshape(-1, 119))[4].astype(float)
OA0 = aligned_twin(OA, EPI, 0)                       # only robot0 aligned (moving)
print('OB reproduces aligned_twin(OA,EPI,1):', np.abs(aligned_twin(OA, EPI, 1) - OB).max())
def hover(o):
    o = o.copy()
    for r in (0, 1):
        o[:, F[f'robot{r}_joint_vel']] = 0; o[:, F[f'robot{r}_joint_acc']] = 0
    return o
mH = {k: Hf(v).mean(0) for k, v in dict(OA=OA, OA0=OA0, OB=OB, OBB=OBB, OH=OH, OMH=OMH, O_up=O_up, O_dn=O_dn).items()}
# recorded phase class means (training rollouts, original network)
H1tr = Hf(obs_tr).reshape(100, 500, 256)
cls = dict(close=H1tr[:, 33:42].reshape(-1, 256).mean(0), post=H1tr[:, 42:50].reshape(-1, 256).mean(0), lift=H1tr[:, 50:91].reshape(-1, 256).mean(0),
           hold1=H1tr[:, 91:150].reshape(-1, 256).mean(0), hold=H1tr[:, 150:].reshape(-1, 256).mean(0))
raw = {0: mH['OA'] - mH['OA0'], 1: mH['OA'] - mH['OB']}
alt0 = mH['OB'] - mH['OBB']
cosv = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
print(f"|raw0| {np.linalg.norm(raw[0]):.3f} |raw1| {np.linalg.norm(raw[1]):.3f}; cos(raw0, raw1) {cosv(raw[0], raw[1]):+.2f}; additivity cos(raw0, OB-OBB) {cosv(raw[0], alt0):+.2f}, norm ratio {np.linalg.norm(alt0)/np.linalg.norm(raw[0]):.2f}")
print(f"cos with phase direction d_n: raw0 {cosv(raw[0], d_n):+.2f}, raw1 {cosv(raw[1], d_n):+.2f}; cos with early-close {cosv(raw[0], mH['OA']-cls['close']):+.2f} {cosv(raw[1], mH['OA']-cls['close']):+.2f}")
D_AL, MREF_AL = {}, {}
for r in (0, 1):
    m_al = mH['OA0'] if r == 0 else mH['OB']
    ortho = [raw[1 - r], mH['O_up'] - mH['OA'], mH['O_dn'] - mH['OA'], mH['OMH'] - mH['OA']] + [cls[k] - m_al for k in ('close', 'post', 'lift', 'hold1', 'hold')]
    D_AL[r] = make_dir2(mH['OA'], m_al, ortho); MREF_AL[r] = m_al
    print(f"r{r}: |d_al| {np.linalg.norm(D_AL[r]):.3f}; fraction of raw difference kept after orthogonalisation: {1/np.linalg.norm(D_AL[r])/np.linalg.norm(raw[r]):.2f}")
phi_al = lambda o, r, Wx=W_orig: (Hf(o, Wx) - MREF_AL[r]) @ D_AL[r]
pct = lambda x: np.round(np.percentile(x, [5, 25, 50, 75, 95]), 2)
for r in (0, 1):
    print(f'--- robot{r}: phi_al percentiles 5/25/50/75/95')
    sets = dict(misaligned_moving=OA, misaligned_hover=OMH, raised4cm=O_up, lowered3cm=O_dn, other_robot_aligned=(OB if r == 0 else OA0),
                self_aligned=(OA0 if r == 0 else OB), both_aligned=OBB, both_aligned_hover=OH)
    for k, v in sets.items(): print(f'   {k:22s} {pct(phi_al(v, r))}')
    for fr in (0.25, 0.5, 0.75, 1.0, 1.25):
        print(f'   frac {fr:4.2f} aligned       {pct(phi_al(aligned_twin(OA, EPI, r, frac=fr), r))}')
    P = ((H1tr - MREF_AL[r]) @ D_AL[r])
    for nm, sl in (('t0-5', slice(0, 6)), ('t6-12', slice(6, 13)), ('t13-20', slice(13, 21)), ('t21-30', slice(21, 31)), ('t31-40', slice(31, 41)), ('t41-50', slice(41, 51)), ('t51-90', slice(51, 91)), ('t91-150', slice(91, 151)), ('t151-499', slice(151, 500))):
        print(f'   train recorded {nm:9s} {pct(P[:, sl])}')
```