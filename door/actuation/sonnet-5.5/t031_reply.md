HYPOTHESIS: the target's 2-step delay combined with a weaker arm degrades the policy's damping loop and halves its push force, and the less favourable door rotations (rot < 0.93) are where the lost margin shows up as stalls.

Lead compensation through the acceleration input makes the loop worse (spectral radius up to 1.1-1.4), and acc is the simulator's own acceleration rather than a finite difference, so the anticipation route through the velocity pathway is out. Reducing the velocity reading is the route that lowers the loop radius (0.88 → 0.65-0.72 at g=1.5). Before I act on this I need to confirm that the ringing predicted by the model actually shows up in the target data: if the delayed damping loop really rings, the target arm velocities and commands should show extra power near a period of about 6 steps compared to training. I'll compare normalised spectra of joint velocity and arm commands in the free-sweep phases.

```python
def psd_norm(X, nfft=64):
    # X [E,T,J] -> average PSD over episodes/windows, normalised by total power; returns freqs and PSD per joint
    E,T,J=X.shape; out=np.zeros((nfft//2+1,J)); n=0
    for e in range(E):
        for s in range(0,T-nfft+1,nfft//2):
            w=X[e,s:s+nfft]-X[e,s:s+nfft].mean(0); w=w*np.hanning(nfft)[:,None]
            out+=np.abs(np.fft.rfft(w,axis=0))**2; n+=1
    out/=n; return np.fft.rfftfreq(nfft), out
def band_frac(X, lo, hi):
    f,P=psd_norm(X); m=(f>=lo)&(f<hi); return P[m].sum(0)/P[1:].sum(0)
seg=slice(60,300)
for nm,O,A_ in [('train',O_tr,A_tr),('target',O_tg,A_tg)]:
    V=O[:,seg,35:42]; AA=A_[:,seg,:7]
    print(nm,'joint_vel power frac in period 4-8 steps (f .125-.25):',band_frac(V,0.125,0.25).round(3))
    print(nm,'arm action  power frac in period 4-8 steps         :',band_frac(AA,0.125,0.25).round(3))
    print(nm,'arm action  power frac period 2-4 (f .25-.5)       :',band_frac(AA,0.25,0.5001).round(3))
    print(nm,'rms |v| per joint:',np.sqrt((V**2).mean((0,1))).round(3),' std of a per joint:',AA.std((0,1)).round(3))
# gripper
for nm,O,A_ in [('train',O_tr,A_tr),('target',O_tg,A_tg)]:
    G=A_[:,seg,7:8]; print(nm,'a_grip band frac 4-8:',band_frac(G,0.125,0.25).round(3),' 2-4:',band_frac(G,0.25,0.5001).round(3))
```