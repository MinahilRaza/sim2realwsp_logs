HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The weight edit F2m reproduces the constant transform at the frame level (max action difference 0.005), and DQ equals the dq_mn mean direction. Yet the surrogate gives target 0.62, where run 80 reported 0.94 for "mean-direction". The likely reason is that Python binds default arguments at definition time. remap_meandir(obs, dzh=DZH, dzm=DZM) may therefore carry a larger shift from cell 79 than today's DZH = 0.037. I will print its defaults and the full surrogate2 loop, to rule out the transformed observation leaking into the dynamics. If the defaults are larger, the 0.94 belongs to a larger perceived shift and must be reinterpreted, possibly as overshooting the geometric 3.7 cm.

```python
print('remap_meandir defaults', remap_meandir.__defaults__)
print('remap_h defaults', remap_h.__defaults__, 'DZ_H', DZ_H, 'DZ_M', DZ_M)
print('build_F2 defaults dzh,dzm', build_F2.__defaults__[1:])
src = inspect.getsource(surrogate2); print(src[1200:3200])
```