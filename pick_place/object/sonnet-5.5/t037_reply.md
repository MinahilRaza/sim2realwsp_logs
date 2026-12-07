HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's anticipatory close is effectively timed in absolute height for the training carton's top, and the network has no carton-height pathway, so it closes at or above the shorter carton's tapered top and the grasps pinch, miss or slip.

With the start-bin condition, the height gate (A2) changes far less behaviour outside its purpose. Training close→open flips drop from 34% to 2.8% of steps (most remaining in the first 30 steps and the pre-grasp dive), and only 9 occur in grasp/lift/carry states. Before the fatal target clamps, closing commands fall to 0-2 (seeds 1, 4, 24, 35, 40: 0; seeds 15, 37: 2 in the gate's transition zone), while successful low clamps keep most of theirs. The contact-only alternative B is worse on both counts. It leaves 1-2 contact-spike closes before every fatal clamp, including the gable-stop spikes of seeds 15 and 37 (g 3.2-3.4), and it changes 144 grasp/lift/carry decisions and 441 low-height decisions in training, because the finger-width condition also fires during real clamps. A2 repurposes two layer-0 units, so the arm residue grew (mean 0.0135, p99 0.147, max 0.50). I'll check where in the task the largest arm-action changes fall, relative to the policy's own action noise in the same phase. Large changes during dive, lift or carry would need a different unit choice.

```python
oA2 = policy_forward(WA2, allobs)[5]; aA2 = np.clip(oA2,-1,1)
dar2 = np.abs(aA2[:,:7]-aO[:,:7]).max(1)
phs = np.concatenate([tr['phases'].reshape(-1,6), tg['phases'].reshape(-1,6)])
tt = np.tile(np.arange(500), 120)
labels = np.full(len(allobs), 'approach', dtype=object)
labels[tt<30]='early'
labels[phs[:,1]]='grasp'; labels[phs[:,2]]='lift'; labels[phs[:,3]]='carry'; labels[phs[:,4]]='placed'
natural = np.abs(np.diff(np.concatenate([atr,atg])[:,:,:7],axis=1)).max(2).reshape(-1)
for lb in ['early','approach','grasp','lift','carry','placed']:
    m = labels==lb
    print(f'{lb:9s} n={m.sum():6d} max-joint |da| mean {dar2[m].mean():.4f} p99 {np.percentile(dar2[m],99):.3f} max {dar2[m].max():.3f} | frac >0.1: {(dar2[m]>0.1).mean():.4f}')
print('natural step-to-step max-joint |da| median', np.median(natural).round(3))
```