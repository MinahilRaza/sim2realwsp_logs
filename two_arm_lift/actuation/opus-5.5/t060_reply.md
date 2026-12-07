HYPOTHESIS: Robot0's joint damping in the target environment is about half the training value, so robot0 moves too fast and overshoots, disturbing the pot during reach, grasp and hold.

The nonlinear model reproduces the training rollouts well: robot0's end effector stays within 1.1 cm of the recording over 20 steps, while switching plants moves it by 3 cm. On target rollouts the error is 2.5-3 cm, as large as the gap between plants, so the uniform kd = 7.07 model is not yet good enough to rank candidates in the target. Two explanations are possible: the joints differ in their fitted damping (j2 had ratio 0.55, and the fitted kd ranged 7.2-8.5), or early contact with the pot in the target breaks the free-motion assumption. I will look at the per-joint-parameter variant (`model_rollout_pj`, with my earlier fitted per-joint parameters), and at how the error grows step by step from start step 0, before any contact. If the per-joint model brings the target error well below the plant gap over the first 10-15 steps, it is usable for comparing candidates on short horizons. If not, the linearised metrics remain my main evidence.

```python
print(inspect.getsource(model_rollout_pj)[:1500])
print('P0 type', type(P0), np.shape(P0) if not isinstance(P0, dict) else list(P0.keys())[:10])
print('P1 type', type(P1), np.shape(P1) if not isinstance(P1, dict) else list(P1.keys())[:10])
```