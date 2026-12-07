HYPOTHESIS: The target gripper's finger force limit is much lower, which makes the fingers open unevenly: finger 0, the one that meets the handle, stalls while finger 1 opens freely; the policy judges the gripper's opening almost entirely from finger 1, concludes it is open, and drives the arm forward, jamming finger 0 against the handle so the grasp never completes.

This counterfactual is the most informative result so far. The arm's advance toward the handle is gated by the finger opening it observes: with both fingers set nearly closed the policy retreats (-22 mm/step along the advance direction), at 0.02 m it advances at +12 and at 0.04 m at +32. But in the configuration seen in the stuck target episodes (finger 0 at 0.022, finger 1 at -0.039) it advances at +28.5, nearly as hard as with both fingers open, while the mirror case gives +21. So the gate reads finger 1 far more than finger 0. In training the fingers moved together, so either finger was a valid proxy; in the target the proxy fails exactly when it matters. A natural repair is to change what the policy reads: make the opening it uses come from finger 0, by moving first-layer weight from the finger 1 input to the finger 0 input in a way that leaves the output unchanged whenever the fingers are symmetric. Before building that, I will measure per phase how each finger observation separately affects the advance and a[7], and check how asymmetric the fingers are in each phase of both datasets, since the hold phase is asymmetric even in training and the edit must not disturb it.

```python
# finger asymmetry by phase in both datasets
def phases(O):
    t = np.arange(500)[None,:].repeat(O.shape[0],0); h=O[:,:,13]; hinge=O[:,:,6]; d=np.linalg.norm(O[:,:,10:13],axis=2)
    return {'reach t<25':(t<25), 'approach 25-45':(t>=25)&(t<45)&(h<0.05), 'entry h<0.3,t45-90':(t>=45)&(t<90)&(h<0.3),
            'turn .3<h<1.4':(h>0.3)&(h<1.4)&(hinge<0.05), 'pull hinge .05-.3':(hinge>0.05)&(hinge<0.3), 'hold hinge>.3':(hinge>0.3),
            'stuck t>150,h<1.4':(t>150)&(h<1.4)}
for name,O in [('train',To),('target',Go)]:
    print(name)
    for k,m in phases(O).items():
        f0=O[:,:,60][m]; f1=O[:,:,61][m]
        print(f'   {k:20s} n={m.sum():6d} f0 mean {f0.mean():.4f} sd {f0.std():.4f} | -f1 mean {(-f1).mean():.4f} sd {f1.std():.4f} | asym f0+f1 mean {(f0+f1).mean():+.4f} q05 {np.quantile(f0+f1,0.05):+.4f} q95 {np.quantile(f0+f1,0.95):+.4f}')

# per-phase separate sensitivity: +5mm opening on finger 0 only / finger 1 only
print('\nchange in advance rate (mm/step) and a7 for +5 mm opening of finger0 only | finger1 only | both  (train states)')
for k,m in phases(To).items():
    S = To[m]
    if len(S)>4000: S = S[np.random.RandomState(0).choice(len(S),4000,replace=False)]
    b = a_out(W,S)
    S0=S.copy(); S0[:,60]+=0.005; S1=S.copy(); S1[:,61]-=0.005; S2=S0.copy(); S2[:,61]-=0.005
    o0=a_out(W,S0); o1=a_out(W,S1); o2=a_out(W,S2)
    print(f'   {k:20s} adv: {1000*(adv_rate(o0)-adv_rate(b)).mean():+6.2f} | {1000*(adv_rate(o1)-adv_rate(b)).mean():+6.2f} | {1000*(adv_rate(o2)-adv_rate(b)).mean():+6.2f}   a7: {(o0[:,7]-b[:,7]).mean():+.3f} | {(o1[:,7]-b[:,7]).mean():+.3f} | {(o2[:,7]-b[:,7]).mean():+.3f}   mean|d arm action| f0:{np.abs(np.clip(o0[:,:7],-1,1)-np.clip(b[:,:7],-1,1)).mean():.3f} f1:{np.abs(np.clip(o1[:,:7],-1,1)-np.clip(b[:,:7],-1,1)).mean():.3f}')
```