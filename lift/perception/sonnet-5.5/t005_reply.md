HYPOTHESIS: the target cube is physically placed about +1 cm further in x, and a second change in the target (holding or grip dynamics) causes the cube to be dropped after lifting.

The shift is real and stays consistent with the eef geometry, since g2c equals cube − eef exactly in both datasets and the eef is unchanged. The target x range is about −0.02 to 0.043, versus ±0.03 in training, which looks like a +1 cm offset on the sampling region. A 1 cm offset alone shouldn't make a lifted cube drop, though. In the failing episodes (0, 10, 11) the reward reaches 1 and then falls back to about 0.2, so the cube is lost after the lift. I'll look at the gripper action, finger positions, cube height and arm actions around the drop, compared with the matched training episode.

```python
def show(e, t0, t1, step=5):
    print(f"--- episode {e}: t, cube z (tg/tr), grip act (tg/tr), finger qpos (tg), finger qpos (tr), g2c tg")
    for t in range(t0,t1,step):
        print(t, O_tg[e,t,2].round(3), O_tr[e,t,2].round(3), A_tg[e,t,7].round(2), A_tr[e,t,7].round(2),
              O_tg[e,t,56:58].round(4), O_tr[e,t,56:58].round(4), O_tg[e,t,7:10].round(3), R_tg[e,t].round(2))
show(10, 80, 260, 10)
```