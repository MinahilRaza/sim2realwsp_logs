HYPOTHESIS: The target robot0 joint impedance controller has about half the damping (zeta ≈ 0.53 instead of ≈ 1.05). Robot0's saturated reach commands drive it about 1.8x faster, it overshoots and pushes the pot, its grasp fails, and robot1 then misses its handle too.

The saved edit is the G1 design from the notes:
- **Row scaling:** robot0 output rows are scaled by 0.851, and joint 1 by 0.5.
- **Damping relays:** seven layer‑0 units (7, 17, 20, 88, 221, 223, 230) now carry robot0 joint velocities 40–46 in tanh's linear regime, with weights of about 0.01. Seven layer‑1 units relay them to the outputs with W2 gains of about 10, adding −1.93·v.
- **Governor:** unit 101 reads joint‑1 velocity with a larger gain, and its layer‑1 relay (unit 107, W2 gain 50) implements the governor.
- **Bias folding:** the old contributions of the repurposed units were folded into the biases. This is why robot1's b2 shifts by up to 0.09 even though robot1's dynamics are unchanged.

The remaining work is to check the design against alternatives in numbers and to reduce side effects. For both I need the closed‑loop reach model and the helper functions built in earlier runs. I will check which of them still exist in the persistent kernel. If they do, I can measure the edit directly. If they are gone, I must rebuild the model before comparing alternatives.

```python
g = {k: type(v).__name__ for k, v in globals().items() if not k.startswith('_') and type(v).__name__ in ('function', 'ndarray', 'dict', 'list', 'float', 'int', 'DataFrame')}
print(len(g))
print({k: v for k, v in g.items() if v == 'function'})
print([k for k, v in g.items() if v != 'function'][:200])
```