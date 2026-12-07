HYPOTHESIS: unknown — the target environment gives identical observations at step 0 and for tens of steps afterwards, so the difference is not a static observation shift; something in the dynamics or in an event that occurs partway through an episode differs.

The last run shows target success is 17/20 against 91/100 in training, with three target failures (episodes 6, 15, 16) that all succeed in training, and several other target episodes with much lower return (0, 8, 18). Matched episodes stay numerically identical until a divergence step that varies from 7 to 100, which suggests an event that happens at a specific time or condition rather than a constant change in physics such as altered gains or mass. I will now look at which observation fields diverge first and how large the jump is at the divergence step, for the early-diverging episodes (6, 15, 19) and the late ones. If the first difference appears in the cube position while the arm is still far away, the cube is being moved externally; if it appears in joint velocities or accelerations, the arm is being perturbed or an actuator is behaving differently.

```python
fields = list(OBS_FIELDS.items())
def first_div(e, thr=1e-4):
    diff = np.abs(Go[e] - To[e])
    per_step = diff.max(axis=1)
    if not (per_step > thr).any():
        return None
    t = int(np.argmax(per_step > thr))
    return t

for e in range(20):
    t = first_div(e, 1e-6)
    if t is None:
        print(e, 'no divergence'); continue
    diff = np.abs(Go[e, t] - To[e, t])
    top = np.argsort(-diff)[:6]
    def fname(i):
        for n, sl in fields:
            if sl.start <= i < sl.stop:
                return f'{n}[{i - sl.start}]'
    # action difference at step before
    adiff = np.abs(Ga[e, max(t-1,0)] - Ta[e, max(t-1,0)]).max()
    print(f'ep {e:2d} first div step {t:3d} (action diff at t-1: {adiff:.2e}) top dims:',
          [(fname(i), float(np.round(diff[i], 5))) for i in top])

# Look in detail at episode 6 around the divergence
e = 6
t = first_div(e, 1e-6)
print('\nEpisode 6 detail around divergence, step', t)
for s in range(max(t-2, 0), t+8):
    print(s, 'cube_pos tr', To[e, s, 0:3], 'tg', Go[e, s, 0:3],
          '| eef tr', To[e, s, 45:48], 'tg', Go[e, s, 45:48])
print()
for s in range(max(t-2, 0), t+8):
    print(s, 'jvel tr', To[e, s, 31:38], '\n   jvel tg', Go[e, s, 31:38])
print()
for s in range(max(t-2, 0), t+8):
    print(s, 'grip qpos tr', To[e, s, 56:58], 'tg', Go[e, s, 56:58], 'act7 tr', Ta[e, s, 7], 'tg', Ga[e, s, 7])
```