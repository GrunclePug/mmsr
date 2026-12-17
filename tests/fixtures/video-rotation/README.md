# Video display rotation fixtures

FFmpeg displays the 320×180 quarter-turn clips at 180×320 whether the
matrix is in the container or in H.264 frame metadata. The two-track clip
adds a larger unrotated default track. The seek clip switches from a
640×360 landscape frame to a 90°-rotated 640×480 frame after two seconds.

```sh
ffmpeg -f lavfi -i 'color=c=blue:s=320x180:r=5:d=1,drawbox=x=16:y=20:w=72:h=48:color=yellow:t=fill' \
  -c:v libx264 -threads 1 -pix_fmt yuv420p -an video-0.mp4
for angle in 90 180 270; do
  ffmpeg -display_rotation:v:0 "$angle" -i video-0.mp4 -c copy "video-$angle.mp4"
done
for angle in 90 270; do
  ffmpeg -i video-0.mp4 -c copy \
    -bsf:v "h264_metadata=display_orientation=insert:rotate=$angle" "video-sei-$angle.mp4"
done
ffmpeg -i video-90.mp4 -f lavfi -i 'color=c=red:s=640x360:r=5:d=1' \
  -map 0:v -map 1:v -c:v:0 copy -c:v:1 libx264 -threads:v:1 1 -pix_fmt:v:1 yuv420p \
  -disposition:v:0 0 -disposition:v:1 default -an video-two-tracks.mp4
ffmpeg -f lavfi -i 'color=red:s=640x360:r=5:d=2' -c:v libx264 -threads 1 -bf 0 \
  -bsf:v 'h264_metadata=display_orientation=insert:rotate=0' -f mpegts before.ts
ffmpeg -f lavfi -i 'color=blue:s=640x480:r=5:d=2' -c:v libx264 -threads 1 -bf 0 \
  -bsf:v 'h264_metadata=display_orientation=insert:rotate=90' -output_ts_offset 2 -f mpegts after.ts
cat before.ts after.ts | ffmpeg -f mpegts -i pipe:0 -c copy -an video-seek.mp4
```
