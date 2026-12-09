HYPOTHESIS: Unchanged. The target controller's ±0.15 per-axis velocity limit, half of training's 0.3, with 2-4 times more base latency, distorts the executed base twist (corrective components relatively doubled), which drives overshoots and extra laps; Fix A restores the intended twist.

The audit is clean. Only W0 columns 34-36 (× 2), W3 rows 0-2 (× 0.5) and b3 entries 0-2 (× 0.5) changed. /work/best_1 is identical to /work/edited. On every recorded target and training state the edited network gives exactly 0.5× the original velocity outputs and identical arm outputs. I'll record the final state and the expected effect in /work/notes.md so it survives a restart, and then give the final answer.

```python
open('/work/notes.md','a').write("""
## FINAL (run 53): submitted = Fix A (= /work/best_1)
- Diff audit: W0 cols 34-36 x2; W3 rows 0-2 x0.5; b3[0:3] x0.5; nothing else. Exact verification on all target/train states.
- Arm-control stage passes velocity with slope ~1, offset ~0.02 m/s (run 52) -> executed twist = 0.5 * intended training twist.
- Expected: success >= current 15/16 (moderate confidence), laps lower than current median ~2 (fewer yaw overshoots/reversals);
  not expected to reach training 0.72 because vy latency (~0.44 s) and box/floor differences remain.
- Velocity outputs are distributed across many h2 units shared with arm (73%), so the output rows are the only clean place to rescale (run 51).
""")
print(open('/work/notes.md').read()[-600:])
```