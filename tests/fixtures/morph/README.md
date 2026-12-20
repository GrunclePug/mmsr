The four frames in `variable.mp4` start at 0, 0.1, 3 and 3.1 seconds.
The 90 × 72 samples display at 16:9. Generate with FFmpeg using

```sh
ffmpeg -f lavfi -i testsrc=size=90x72:rate=10 \
  -vf "select='eq(n,0)+eq(n,1)+eq(n,30)+eq(n,31)',setsar=64/45" \
  -frames:v 4 -fps_mode vfr -c:v mpeg4 -bf 0 -threads 1 variable.mp4
```
