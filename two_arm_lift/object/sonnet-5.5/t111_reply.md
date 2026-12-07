HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle. Arms therefore end up stuck radially inward of the bar, mostly with a finger on top of the bar, with the policy pushing down harder than outward. A secondary effect: it holds the pot about 2.8 cm lower than in training.

Raising the upper edge to 4.5 cm (E5) increases robot0's stuck coverage from 0.56 to 0.70. However, in aligned states 3-4.5 cm above the handle the command turns upward (+5.3 mm/step), and the model shows robot0 hovering in 1 of 20 target episodes. The cause is a trap at the window's upper edge: wherever the net vertical command of an aligned gripper is upward inside the window, the gripper is pushed to the top edge and stays there with open fingers.

I'm rejecting E5, and I need to confirm that E4 has no such trap. I'll bin aligned target states (inward offset < 2 cm) by height within E4's window and report the net commanded vertical motion. I'll also test a height-tapered variant (E6) whose drive weakens toward the top of the window. If E4's net command is downward in every bin, it is safe as saved. If the top bin is upward, the taper should remove the trap while keeping the stall correction at about 1.7-2 cm.

```python
def aligned_bins(Wx, m_units=(71,224), bins_=(0.01,0.02,0.025,0.03,0.035,0.045)):
    out_=[]
    for r, d_ in ((0,d0t),(1,d1t)):
        hz = -O_[..., 15+3*r]; inward = (-d_[...,1]) if r==0 else d_[...,1]
        e_ = 2*O_[...,2] - (O_[...,9]+O_[...,12])/2 - 0.81
        base_m = (np.abs(inward)<0.02)&(e_<0.02)
        s_ = f'r{r}:'
        for i_ in range(len(bins_)-1):
            mm = base_m&(hz>=bins_[i_])&(hz<bins_[i_+1])
            if mm.sum()<5: s_ += f' [{bins_[i_]*100:.1f}-{bins_[i_+1]*100:.1f}] n{mm.sum()}'; continue
            Ox = O_[mm]; Ox = Ox[np.random.default_rng(4).choice(len(Ox), min(80,len(Ox)), replace=False)]
            z0_ = cart_of(Ox, policy_act(orig,Ox), r)[:,2].mean()*1000; z1_ = cart_of(Ox, policy_act(Wx,Ox), r)[:,2].mean()*1000
            g_ = gate_vals(Wx, Ox, m=m_units)[r].mean()
            s_ += f' [{bins_[i_]*100:.1f}-{bins_[i_+1]*100:.1f}] n{mm.sum()} gate {g_:.2f} z {z0_:+.0f}->{z1_:+.0f}'
        out_.append(s_)
    return out_
print('E4:'); [print('  ', l_) for l_ in aligned_bins(WE4)]
# training states (as if target): oracle gate on train aligned states using E4 drive vectors
for r, d_ in ((0,d0r),(1,d1r)):
    hz = -tr['obs'][..., 15+3*r]; inward = (-d_[...,1]) if r==0 else d_[...,1]
    e_ = 2*tr['obs'][...,2] - (tr['obs'][...,9]+tr['obs'][...,12])/2 - 0.81
    s_ = f'TR-as-target r{r}:'
    for lo_, hi_ in [(0.01,0.02),(0.02,0.03),(0.03,0.035)]:
        mm = (np.abs(inward)<0.02)&(e_<0.02)&(hz>=lo_)&(hz<hi_)
        if mm.sum()<5: continue
        Ox = tr['obs'][mm]; Ox = Ox[np.random.default_rng(5).choice(len(Ox), min(80,len(Ox)), replace=False)]
        pc = preclip_all(WB4, Ox); p2 = pc.copy(); p2[:, 8*r:8*r+7] += VE3[r]
        s_ += f' [{lo_*100:.0f}-{hi_*100:.1f}] n{mm.sum()} z {cart_of(Ox, np.clip(pc,-1,1), r)[:,2].mean()*1000:+.0f}->{cart_of(Ox, np.clip(p2,-1,1), r)[:,2].mean()*1000:+.0f}'
    print(s_)
```