HYPOTHESIS: the cube is about three times heavier in the target environment; this adds arm load in holds, makes the cube slide and rotate in the fingers and occasionally drop, and turns sloppy contacts (a finger on a misaligned or diagonal cube) into stalls, jams or a tipped cube; once the cube lies on another face the policy freezes on the out-of-range tilt reading, exactly as in its training failures.

The sideways error at descent is a lag plus a bias (0.23 times the initial offset plus 5.5 mm), and offsets of 12 mm or more account for 8 of the 13 knocked cubes in training. But the bigger lesson is about the failures themselves. All nine training failures did lift the cube and then lost it, and seven end with the cube lying on another face (tilt 90°) and the policy frozen. So "cube dropped or tipped, then no recovery" is the policy's standing weakness, and a heavier cube simply produces more drops and tips. Before choosing edits I need to understand the drops. I will reconstruct the gripper command state (my recollection of robosuite is that the gripper integrates the sign of a7 at 0.2 per step between -1 and +1 – an assumption I will check against the recorded finger motion). Then I will check whether the mid-hold drops (target episodes 0 and 8, and the training failures) happen when a7 hovers around zero and the integrated grip command sags. If so, grip firmness during holds is a concrete, physically justified target for an edit; if the grip command stays saturated at the drop, the cube is being pulled out by its weight and shaking instead.

```python
def grip_state(a7, speed=0.2, c0=-1.0):
    c = np.empty(len(a7)); cur = c0
    for t in range(len(a7)):
        cur = np.clip(cur + speed * np.sign(a7[t]), -1, 1); c[t] = cur
    return c

# validate the integrator assumption on free closing/opening: the finger target implied by c is 40*(1-c)/2 mm per finger -> opening target 40*(1-c)
best = []
for speed in (0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 1.0):
    errs = []
    for i in range(100):
        c = grip_state(Ta[i, :, 7], speed)
        tgt_open = 40 * (1 - c)                 # mm, total opening target
        op = opening(To[i])
        free = np.zeros(500, bool); free[1:80] = True      # before any cube contact
        errs.append(np.abs(op[1:][free[1:]] - tgt_open[:-1][free[1:]]).mean())
    best.append((speed, np.mean(errs)))
print('mean |opening - integrator target| in free motion (mm) by assumed speed:', [(s, round(e, 2)) for s, e in best])

# time course in one episode around closing: opening, sign(a7), integrator c
i = 1; c = grip_state(Ta[i, :, 7])
print('train ep1 t=78..100: a7 sign', np.sign(Ta[i, 78:100, 7]).astype(int))
print('   integrator c        ', c[78:100].round(1))
print('   opening target mm   ', (40 * (1 - c[78:100])).round(0))
print('   opening observed mm ', opening(To[i, 79:101]).round(0))

# hold-phase grip command statistics
for nm, O, A, S, m in (('train', To, Ta, Ts, mtr), ('target', Go, Ga, Gs, mtg)):
    cs = np.array([grip_state(A[i, :, 7]) for i in range(O.shape[0])])
    ch = cs[:, :-1][m]
    print(f'{nm} holds: P(c=1) {np.mean(ch > 0.99):.3f}  P(c<=0.6) {np.mean(ch <= 0.61):.3f}  P(c<=0.2) {np.mean(ch <= 0.21):.4f}  P(c<=0) {np.mean(ch <= 0.01):.4f}  min {ch.min():.1f}')

# drops: lifted (z>0.84) then cube back on table (z<0.825) -- list them with the grip command in the 30 steps before
print('\ndrop events: env ep t_drop | c in the 12 steps before the cube leaves z>0.84 | a7 mean over 20 steps before | opening before | tilt before | g2c xy before')
for nm, O, A, S in (('train', To, Ta, Ts), ('target', Go, Ga, Gs)):
    for i in range(O.shape[0]):
        c = grip_state(A[i, :, 7]); s = S[i] > 0
        ends = np.where(s[:-1] & ~s[1:])[0]
        for te in ends:
            # real drop: cube reaches the table within 30 steps
            if (O[i, te:te + 30, 2] < 0.825).any():
                print(f'  {nm:6s} ep{i:3d} t={te:3d} | c: {" ".join(f"{x:+.1f}" for x in c[te-11:te+1])} | a7 mean {A[i, te-20:te, 7].mean():+.2f} frac>0 {np.mean(A[i, te-20:te, 7] > 0):.2f} | open {opening(O[i, te-5]):5.1f} | tilt {tilt_deg(O[i, te-5]):5.1f} | g2c xy {np.linalg.norm(O[i, te-5, 7:9])*1000:5.1f} z {O[i, te-5, 9]*1000:+5.1f}')
```