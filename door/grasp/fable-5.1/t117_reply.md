HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and eef arrival at the lever; the policy's own gripper command oscillates during opening, so a decisive-open readout from the network's opening-window detector units (136/250) keeps the finger moving at cap speed so the fingertip clears the lever, and closes firmly once the handle is turned.

The apparent "early onsets" are not real early openings: in those slow-approach episodes the arm stalls for ~15 steps at ≈11.7 cm and the whole network flip-flops every step (h136 alternates −0.95/+0.97, the original a7 alternates ±1 as well), so the fingers do not move in either version; from ≈7 cm on the edited command becomes a steady −1 while the original kept flipping. So the edit changes exactly what it should: the gripper command in the policy's own opening window and the hold after latch release, nothing else (arm actions bit-identical). I will finalize: verify the stored tensors on disk against the computed edit, write the final verification numbers into the notes, and then give the final answer.

```python
files = sorted(os.listdir('/work/edited')); print('edited files:', files)
W2disk = load('W2'); print('disk W2 differs from original at:', np.argwhere(W2disk != load_original('W2')).tolist(), ' values:', W2disk[7, 136], W2disk[7, 250], ' orig:', load_original('W2')[7, 136].round(3), load_original('W2')[7, 250].round(3))
print('best_1 copy matches:', all(np.array_equal(np.load(f'/work/best_1/{f}'), np.load(f'/work/edited/{f}')) for f in files if f.endswith('.npy')) if any(f.endswith('.npy') for f in files) else 'n/a')
open('/work/notes.md', 'a').write("""
## Final verification of saved edit (runs 111-115)
- Saved: W2[7,136] -0.037 -> -0.7, W2[7,250] -0.013 -> +0.5 (readout/output-pathway edit; W0,b0,W1,b1,b2 untouched). Copy in /work/best_1.
- Per-episode: window decisive improved in 99/100 train, 20/20 target eps (0.45->0.83, 0.38->0.80). Mid-opening (fingers 0.005-0.033): decisive 0.54->0.97 / 0.46->0.95, open 0.99.
- Target gripper premise: 3 consecutive negative commands -> finger speed 0.046 (q75 0.050 = cap), 2 -> 0.028, 1 -> 0.003.
- Onset of sustained open: d med 0.054->0.062 (natural range 0.043-0.081), ~3 steps earlier. Apparent onsets at ~0.117 are stall-oscillation episodes (no net finger motion, same as original).
- Far phase (t<25) open-frac mean 0.16->0.09, max increase 0.16 (2 eps). Preopen 0.20->0.23. Turn mean -0.03->+0.01 (open 0.55->0.50). Pull open 0.36->0.00, done a7=+1.0 (hold) -> also fixes ep1-type drift-back failure.
- Arm actions identical; overall a7 sign flips in 9.3% of steps.
""")
print('notes written')
```