HYPOTHESIS: the target gripper actuates ~3x more slowly, and the memoryless policy's phase transitions (carry onset after closing, back-off after opening) are triggered by arm/carton configuration rather than finger state, so the arm moves on before the fingers have closed (missed/toppled grasp) or opened (carton carried away instead of released).

The policy is strongly dependent on joint_vel/joint_acc inputs (actions change by 0.3–0.6 when they are scaled by 1/3), so a uniform arm slowdown would push it out of distribution unless the velocity inputs are rescaled too — and 54% of arm outputs are saturated, so a linear rescale of W2 does not give a uniform slowdown anyway. Before choosing, I will check the two target failures that reached "carry" but never "place" (seeds 4 and 17) to see whether the slow opening causes a second failure mode at release, and look at a target success (seed 15) to see what allowed the slow grasp to work there.

```python
show(16, 170, 260, 4)   # seed 17 target
show(3, 180, 240, 4, O_tr, A_tr, 'tr')   # seed 3 train placing (for comparison of release)
```