# zgenerator

Generates a Z channel (EXR, 32-bit float by default, channel `Z`) from a video or an image sequence.

## Installation

Linux and an NVIDIA GPU with 6 GB of free VRAM (recommended).

### Debian package

Download the `.deb` from [Releases](https://github.com/c4p0/zgenerator/releases) and install it:

```bash
sudo apt install ./zgenerator_0.4.6_amd64.deb
zgen-setup
```

`zgen-setup` downloads PyTorch, CUDA and other libraries for your user, in
`~/.local/share/zgenerator`: about 4 GB to download and 8 GB on disk. It runs by itself the first
time you open the app. Packages already in your [uv](https://docs.astral.sh/uv/) cache are reused.
Your system's CUDA is not used or changed: PyTorch needs its own exact versions. The commands are `zgen`, `zgen-gui` and `zgen-view`, without `uv run`.

To uninstall: `zgen-setup --remove`, then `sudo apt remove zgenerator`.

### From source

Requires [uv](https://docs.astral.sh/uv/) and ffmpeg.

```bash
git clone https://github.com/c4p0/zgenerator.git
cd zgenerator
uv sync
```

The models are downloaded from Hugging Face on first use.

## Usage

```bash
uv run zgen shot.mov -o out/shot.####.exr --start-frame 1001 --preview out/preview.mp4
uv run zgen "plates/sh010.####.exr" -o out/sh010.####.exr --colorspace acescg
uv run zgen clip.mov -o out/clip.####.exr --frames 51-150 --colorspace "S-Log3 S-Gamut3.Cine"
uv run zgen "plates/sh010.####.exr" -o out/sh010.####.exr --mode metric --focal-mm 35 --sensor-mm 24.9
uv run zgen-view shot.mov "out/shot.####.exr" --start-frame 1001
```

## Modes

- `relative` (default): disparity normalized to 0-1 per shot, 1 = near. `--invert` flips it.
- `inverse`: 1/Z in 1/meters, higher = nearer.
- `metric`: Z in meters.

`inverse` and `metric` need the focal length or a measured distance.

`relative` is proportional to 1/Z except for an unknown offset: it is not linear distance.
Range and scale are constant within each shot; they are not comparable between shots.

## File size

`--half` writes Z in 16-bit float. Files are much smaller: a 4K frame went from 24.8 to 1.4 MB. The
error in `relative` mode is below 0.00025. In `metric` mode precision drops with distance: steps of
about 6 cm at 100 m. The default is 32-bit.

## Real scale from a measured distance

```bash
uv run zgen shot.mov -o out/shot.####.exr --mode metric --focal-mm 35 --sensor-mm 24.9 \
  --ref-distance 1001,1920,1080,3.5
```

`FRAME,X,Y,METERS`: distance from the camera to a pixel, using the coordinates Nuke shows (y from
the bottom, at the original resolution). It can be repeated; with two or more, zgen reports how well
they agree. It also works without the focal length: the measurement is taken as Z, so pick a point
near the center.

## Subject matte

```bash
uv run zgen shot.mxf -o out/shot.####.exr --start-frame 0 --matte "mattes/shot.####.exr"
```

The matte defines the edge of the Z: useful for hair and for dark subjects on a dark background.
Frame numbers must match, or use `--matte-offset` (matte frame minus clip frame). It corrects model
errors of up to about 17 px in 4K. The channel is detected automatically; set it with
`--matte-channel`.

## Graphical interface

```bash
uv run zgen-gui                  # or: uv run zgen-gui "/path/shot.mov"
```

Layout inspired by Sammie-Roto 2: viewer, slider, points and console on the left; Depth, Camera,
Matte and Output tabs on the right.

1. Drop the shot on the viewer (or Ctrl+O) and choose its colorspace.
2. Optional: mark the range with I / O.
3. Click **Generate Z**. When it finishes, the RGB / Z wipe opens.

- In metric or inverse mode, clicking in the viewer adds a measured distance.
- The matte is shown in red over the shot: use it to check the offset.
- Cancelling keeps the finished work; running again with the same settings resumes.
- The viewer uses 1280 px proxies. The Z value under the cursor is approximate; the EXR is written
  at the original resolution.
- The settings of each shot are remembered: mode, camera, points, range, matte and output.
  File > Reset shot settings goes back to the defaults. *Overwrite existing EXRs* is never remembered.
- F1 shows the shortcuts.

## Z inside the original EXR

`--with-rgb` writes a single EXR with the source's channels, metadata and data window plus `Z`.
From video, PNG or DPX it stores RGB as half with the file's values, unconverted: assign the
source's colorspace when reading it. Multipart and deep EXRs, and those with integer channels or an
existing `Z`, are not supported.

## From Nuke

Add this to `~/.nuke/init.py` and restart Nuke:

```python
nuke.pluginAddPath("/path/to/zgenerator/nuke")  # .deb: "/usr/lib/zgenerator/nuke"
```

1. Select the plate's Read and create the node: Tab > `ZGen` (Nodes > zgenerator menu).
2. Choose the mode and click **Generate Z**. Cancelling from the progress bar keeps the finished
   work; running again resumes.
3. When it finishes, it creates a Read with the Z, joined to the plate with a Copy.

- It processes the Read's file, not the nodes in between.
- `measured point` and `distance m` are equivalent to `--ref-distance`; drag the point in the viewer.
- Nuke's automatic colorspace is ignored. Set it by hand in the Read or in the node.
- `cuts` is set to `none`: change it to `auto` if the clip contains several shots.

## Behavior

- Running the same command again resumes. EXRs from another run are not replaced without
  `--overwrite`.
- Cuts are detected automatically. If a continuous shot gets a false one: `--cuts none`.
- Missing frames: it stops and lists them. `--allow-missing` continues with the existing ones.
- EXRs are assumed to be linear Rec.709 unless they declare AP1 primaries. For log or ACES:
  `--colorspace`. Color only affects what the model sees.
- Temporary cache in `.zgen_cache`, next to the output: about 3.5 MB per frame. Deleted at the end.
  The space is reserved at the start: if it does not fit, you are told before processing.
- It never writes over the input video, sequence or matte, not even with `--overwrite`.
- The matte must have the same aspect ratio as the shot; its resolution may differ.
- A damaged image stops the process. A video with decoding errors gives a warning.
- Two processes cannot write the same output at once.

## Performance

RTX 5070 and a 24-thread CPU, 4K H.264 MXF in S-Log3: 100 frames in 13 s and 423 in 42 s, with
4.1 GB of VRAM and 4.4 GB of RAM. Each 4K frame takes about 24 MB.

## Limitations

- The Z is estimated. It is less reliable on hair, transparency, reflections and motion blur.
- Metric scale can be far off when there are no objects of recognizable size: in the synthetic test
  scene it came out at 0.57 times the real one. With `--ref-distance`, the mean error dropped to 3%.
- Anamorphic footage must be desqueezed first.

## Tests

```bash
uv run pytest                                               # no GPU; also runs on GitHub
blender -b --factory-startup -P tests/blender/make_gt.py -- /tmp/gt 48
uv run python tests/blender/evaluate.py /tmp/gt             # error against true Z, with GPU
```

## Building the .deb

`packaging/deb/build.sh` packages the last commit into `dist/`.

## License

Copyright (C) 2026 Hector Capossiello

zgenerator is distributed under the [GNU AGPL v3](LICENSE) (`AGPL-3.0-only`), without warranty.

- `src/zgenerator/vendor` is third-party code and keeps its Apache-2.0 license.
- The models, Video Depth Anything Small and DA3METRIC-LARGE, are Apache-2.0. They are not included:
  they are downloaded on first use.
