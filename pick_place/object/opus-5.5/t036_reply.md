HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's descent and close commit form a fixed, mostly open-loop program that lands its first closure 0-4 cm above the short carton's top. Episodes fail when that closure pinches the gable top and is accepted as a grasp, and succeed when the first closure misses cleanly and the learned "missed-grasp → re-open and go lower" retry takes over.

The seed-paired commits split cleanly. In 6 of the 10 failures (seeds 1, 4, 24, 35, 39, 40) the sustained close happens at exactly the training step and height (e.g. 0.944 vs 0.944, 0.964 vs 0.964), 0.4-3.9 cm above the short top. In the successes the sustained commit comes 10-15 steps later and lands at a remarkably consistent 0.889-0.905 m, i.e. 2-3.6 cm below the short top: the right body region. The retry therefore lands the gripper at the correct depth, and it would help to know whether that is through feedback (e.g. a brief finger or top contact) or by chance. I'll trace each target success from its first brief closure attempt to the sustained commit (grip, hand z, opening, contact flags). If the retry descent stops at a consistent height because of contact or finger-state feedback, that mechanism might be engaged deliberately; if it is open-loop, I'll go for deepening the first attempt.

```python
for i in [0,2,6,7,8,9,10,12]:
    s=seeds_tg[i]; o=tg['obs'][i]; a=tg['actions'][i]; k=commit_idx(a[:,7]); 
    first=np.argmax((a[:,7]>0.3)&(np.arange(500)>30))
    cd=cmd_disp(o[first-2:k+4],a[first-2:k+4])[:,2]
    print(f'seed {s}: first close-attempt {first} (z {o[first,51]:.3f}), sustained commit {k} (z {o[k,51]:.3f}), short top 0.925')
    print('   t:', ' '.join(f'{t}' for t in range(first-2,k+4,2)))
    print('   z:', ' '.join(f'{o[t,51]:.3f}' for t in range(first-2,k+4,2)))
    print('grip:', ' '.join(f'{a[t,7]:+.1f}' for t in range(first-2,k+4,2)))
    print('   q:', ' '.join(f'{o[t,60]-o[t,61]:.3f}' for t in range(first-2,k+4,2)))
    print(' vzc:', ' '.join(f'{1000*cd[t-first+2]:+.0f}' for t in range(first-2,k+4,2)))
```