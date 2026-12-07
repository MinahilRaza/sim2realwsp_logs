HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on joints 0–3 and 5, while wrist joints 4 and 6 lose less. This nearly doubles the low‑frequency gain from action to joint speed. Saturated reach commands overshoot the handle, and the slow joint‑1 loop in the hold oscillates and drops the pot.

The counterfactual passes on recorded target states confirm the edit acts as intended:
- **Braking slopes:** the action change brakes against speed on every robot0 joint. Slopes run from −1.0 to −2.0 (shallower than −1.93 where the action clip truncates), and joint 1 reaches −3.4 because of the governor; correlations are −0.6 to −0.9.
- **Fast joint 1:** where joint 1 moves faster than 0.18 rad/s (mean 0.265, about 1.7× the training top speed), the action goes from +0.90 to −0.78.
- **Episode 5 reach overshoot:** a1 changes from a saturated +1 to −0.45…−1.
- **Episode 8 hold oscillation:** a1 opposes the 0.2–0.38 rad/s swing with −1 instead of pushing along it.

I am stopping edits here. G1 is the best‑supported design: it beats row‑scaling, velocity‑input rescaling, pure linear damping and V2 on the target reach. Its remaining weaknesses are known and bounded: the relay side effect of about 0.04 in action, and joint‑1 hold gain at 0.57×. This last run records the final check in the notes and confirms that the saved edit and best_1 still agree.

```python
with open('/work/notes.md', 'a') as fh:
    fh.write("""
- Final check (run 64): on target states, d(action) vs v slopes j0..j6 = -1.03,-3.36,-1.01,-1.76,-1.41,-1.27,-1.98 (clip-truncated; corr -0.6..-0.9). j1 fast (v1>0.18, mean .265): a1 +0.90 -> -0.78. Ep5 reach overshoot: a1 +1 -> -0.45..-1. Ep8 hold swing: a1 opposes velocity (-1).
- SUBMITTED: G1 (saved run 63, = best_1).
""")
print(all(np.array_equal(load(n), np.load(f'/work/best_1/{n}.npy')) for n in NAMES), edited())
```