# zgenerator

<a href="README.md"><img src="docs/en-on.svg" alt="English" height="32"></a>
<a href="README.es.md"><img src="docs/es-off.svg" alt="Español" height="32"></a>

Generates a Z channel (EXR, 32-bit float by default, channel `Z`) from a video or an image sequence.

The web viewer, `zgen-view`, with a live-action shot:

![Wipe between RGB and Z](docs/viewer-en.webp)

## Examples

Original | Z (`relative` mode) | Fog added using the Z:

![Original, Z and fog](docs/example-fog.webp)

Original | Z | Background defocused using the Z:

![Original, Z and defocus](docs/example-defocus.webp)

The window, with the queue running:

![Window of zgen-gui](docs/window-en.webp)

Images from [Tears of Steel](https://mango.blender.org), [Sintel](https://durian.blender.org) and
[Big Buck Bunny](https://peach.blender.org), (c) Blender Foundation, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), modified. The fog and
the defocus are only an illustration: zgenerator generates the Z, and the effect is done in your compositor.

## Installation

- Linux or Windows 10/11 (64-bit), with an NVIDIA GPU. 6 GB of free VRAM recommended.
- macOS 15 or later, with Apple Silicon.

The packages for Windows and macOS are in beta: please [report](https://github.com/c4p0/zgenerator/issues) what
fails. The OpenFX plugin is for Linux and Windows.

### Debian package

Download the `.deb` from [Releases](https://github.com/c4p0/zgenerator/releases) and install it:

```bash
sudo apt install ./zgenerator_0.4.8_amd64.deb
zgen-setup
```

`zgen-setup` downloads PyTorch, CUDA and other libraries for your user, in
`~/.local/share/zgenerator`: about 4 GB to download and 8 GB on disk. It runs by itself the first
time you open the app. Packages already in your [uv](https://docs.astral.sh/uv/) cache are reused.
Your system's CUDA is not used or changed: PyTorch needs its own exact versions. The commands are `zgen`,
`zgen-gui`, `zgen-view` and `zgen-queue`, without `uv run`.

To uninstall: `zgen-setup --remove`, then `sudo apt remove zgenerator`.

### Windows

Download `zgenerator_*_windows_x64.exe` from [Releases](https://github.com/c4p0/zgenerator/releases) and open it. It is
not signed yet, so Windows may show a warning: click *More info* and *Run anyway*. It does not need
an administrator. The first time you open zgenerator it downloads PyTorch and CUDA: about 4 GB, and 8 GB on disk.

To uninstall: *Settings > Apps*.

### macOS

Download `zgenerator_*_macos_arm64.dmg` from [Releases](https://github.com/c4p0/zgenerator/releases), open it and drag
zgenerator to *Applications*. It is not signed by Apple yet, so the first time macOS blocks it: go to
*System Settings > Privacy & Security* and click *Open Anyway*. Then it opens Terminal and downloads PyTorch.

The commands are in `/Applications/zgenerator.app/Contents/Resources/bin`. To uninstall, run `zgen-setup --remove`
from that folder, which also removes the OpenFX plugin, and delete the app.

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

- View > Language changes between English and Spanish at once. The first time it uses the system's
  language. The web viewer has its own button. The console and the terminal are in English.
- In metric or inverse mode, clicking in the viewer adds a measured distance.
- The matte is shown in red over the shot: use it to check the offset.
- Cancelling keeps the finished work; running again with the same settings resumes.
- The viewer uses 1280 px proxies. The Z value under the cursor is approximate; the EXR is written
  at the original resolution.
- The settings of each shot are remembered: mode, camera, points, range, matte and output.
  File > Reset shot settings goes back to the defaults. *Overwrite existing EXRs* is never remembered.
- F1 shows the shortcuts.

## Processing queue

Processes many shots one after another. If one fails, it is noted and the rest go on.

In `zgen-gui`, the **Queue** tab at the bottom: *Add* takes the current shot, several files or a whole
folder with its subfolders; you can also drop several files. Each shot keeps a copy of its settings:
those saved for that shot or, if there are none, the current ones. *Selection* reorders, retries,
cancels, removes or applies the current settings to several shots. Closing the window stops the work;
the shots stay in the queue.

From the terminal:

```bash
uv run zgen-queue add -- shot.mov -o out/shot.####.exr --mode metric --focal-mm 35 --sensor-mm 24.9
uv run zgen-queue scan /shots/day1 --output-dir /shots/z -- --half    # every video and sequence
uv run zgen-queue run                                                 # process
uv run zgen-queue list
uv run zgen-queue retry --failed
```

- What goes after `--` are the usual `zgen` options. Without `--output-dir`, each Z goes to a `zgen`
  folder next to its shot.
- Two shots that would write the same files are rejected when adding them. Existing EXRs of another
  run are not replaced without `--overwrite`.
- The queue is on disk: after a crash or a power cut, `run` continues where it was.
- If a shot does not fit on the disk, the queue pauses: free space, then `retry --failed` and `resume`.
- Also: `pause`, `resume`, `cancel`, `remove`, `move` and `log`. See `zgen-queue --help`.

### Several GPUs

`run` uses all of them, one shot per GPU. To choose: `--gpus 0,2`, or *Options* in the window. A single
shot is not split between GPUs.

### Several computers

They share a folder (NFS, SMB...); no server is needed. On each computer:

```bash
uv run zgen-queue use /mnt/shared/zgen_queue
uv run zgen-queue run --watch
```

- `--watch` waits for more shots when the queue is empty.
- All of them must see the footage and the outputs under the same path. If not:
  `run --map /mnt/shots=/media/shots`.
- If a computer goes down, another one takes its shot after a minute and resumes it.
- Use the same version of zgenerator and the same `$OCIO` on all of them: otherwise a half-done shot
  cannot be resumed by another one.
- `use` without a folder goes back to your private queue.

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

- Windows: `C:/Users/YOU/AppData/Local/Programs/zgenerator/nuke`
- macOS: `/Applications/zgenerator.app/Contents/Resources/nuke`

1. Select the plate's Read and create the node: Tab > `ZGen` (Nodes > zgenerator menu).
2. Choose the mode and click **Generate Z**. Cancelling from the progress bar keeps the finished
   work; running again resumes.
3. When it finishes, it creates a Read with the Z, joined to the plate with a Copy.

**Send to queue** adds the shot to the [queue](#processing-queue) and leaves Nuke free. With several
ZGen nodes selected, it sends all of them. The queue is processed from `zgen-gui` or with
`zgen-queue run`; then **Load result** creates the Read and the Copy.

- It processes the Read's file, not the nodes in between.
- `measured point` and `distance m` are equivalent to `--ref-distance`; drag the point in the viewer.
- Nuke's automatic colorspace is ignored. Set it by hand in the Read or in the node.
- `cuts` is set to `none`: change it to `auto` if the clip contains several shots.

## From Natron and other OpenFX hosts

An OpenFX plugin, `ZGenOFX`, generates the Z and outputs it as an image. Tested in Natron 2.5 and 2.6, in Nuke 17
and in DaVinci Resolve Studio 21, on Linux. In Nuke, the node of the previous section fits better.

The `.deb` installs it in `/usr/OFX/Plugins`, and the Windows installer, if you tick its box, in
`C:\Program Files\Common Files\OFX\Plugins`. On macOS, `zgen-setup --ofx` installs it in `/Library/OFX/Plugins`.
From source, on Linux, build it (requires g++ and zlib1g-dev) and tell the
host where it is:

```bash
ofx/build.sh
export OFX_PLUGIN_PATH="$HOME/.local/share/zgenerator/OFX"
```

For the Natron menu, add this to `~/.Natron/initGui.py`:

```python
import sys
sys.path.append("/path/to/zgenerator/natron")  # .deb: "/usr/lib/zgenerator/natron"
import zgen_natron
zgen_natron.add_menu()
```

1. In Natron, select the Reads and use the menu zgenerator > **ZGen from the selected Reads**. In other hosts,
   create the node and choose the video, or one frame of the sequence, in `File`.
2. Choose the mode and click **Generate Z**, or **Send to queue** and, when it ends, **Reload**.
3. The node outputs the Z in RGB, or the source's RGB with the Z in alpha (`Show`).

- It processes the file, not the nodes in between.
- In a proxy, the Z is not averaged: that would invent depths between the subject and the background.
- `Frame offset` is for hosts whose shots do not start at the file's frame number.

### DaVinci Resolve

Tested in DaVinci Resolve Studio 21 for Linux, with videos. Not tested with image sequences, retimed clips
or color managed projects. On Windows and macOS (beta), the plugin is tested in a test host, not yet in Resolve.

1. Install the plugin and restart Resolve:
   - **Linux:** install the `.deb` and run `zgen-setup` if you have not done it yet. If you built the plugin
     from source, start Resolve from the terminal where you set `OFX_PLUGIN_PATH`.
   - **Windows:** in the installer, tick *OpenFX plugin for DaVinci Resolve*. It asks for administrator
     permission. Then open zgenerator once, so that it downloads what it needs. If zgenerator is already
     installed, run `zgen-setup --ofx` in a terminal instead.
   - **macOS:** use Resolve from the Blackmagic Design website: the one from the App Store may not work with
     plugins from others. The first time you open zgenerator, Terminal offers to install the plugin: answer `y`.
     If zgenerator is already set up, and after each update, run this in Terminal:
     `/Applications/zgenerator.app/Contents/Resources/bin/zgen-setup --ofx`
2. Add `ZGenOFX`, in the `zgenerator` group:
   - **Edit:** Effects > Open FX. Drag it from Filters to the clip, or from Generators to the timeline.
   - **Color:** Effects. Drag it to a node.
   - **Fusion:** add the tool `ZGenOFX` and connect it to the clip.
3. In `File`, choose the original video of the clip. The plugin does not take it from the timeline.
4. Set `Frame offset` to 1, also in trimmed clips: with videos, Resolve counts from 0.
5. Choose the `Mode`. For a trimmed clip of a long video, enable `Limit range` and enter `From` and `To`, in
   frames of the video.
6. Click **Generate Z**. Resolve does not respond until it ends, shows no progress and cannot cancel. For long
   shots, use **Send to queue**, run `zgen-queue run` in a terminal and, when it ends, click **Reload**. The
   *Queue* tab of zgenerator also shows and runs it.
7. In `Show`, choose `Z in RGB` to see the Z, or `Source RGB, Z in alpha` to keep the image.

The EXRs are in the `zgen` folder next to the video, or where `Z file` says, for use in other programs.

| Problem | What to check |
|---|---|
| `ZGenOFX` is not in the list | Resolve was restarted, and `ZGen.ofx.bundle` is in `/usr/OFX/Plugins` (Linux, from 0.4.7) or in `C:\Program Files\Common Files\OFX\Plugins` (Windows, from 0.5.0b2) or in `/Library/OFX/Plugins` (macOS, from 0.5.0b3) |
| It says that zgenerator is not set up | Open zgenerator, or run `zgen-setup`, and wait for the download |
| The image is black | The Z of that frame does not exist: check `Status`, `Limit range` and `Frame offset`. Edit and Color show no error |
| The Z is one frame off | `Frame offset` is 1 |
| It says that the EXRs belong to another run | You changed the settings: enable `Overwrite` or choose another `Z file` |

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

`packaging/deb/build.sh` packages the last commit into `dist/`. It requires g++ and zlib1g-dev.

## License

Copyright (C) 2026 Hector Capossiello

zgenerator is distributed under the [GNU AGPL v3](LICENSE) (`AGPL-3.0-only`), without warranty.

- `ofx/include` is from [OpenFX](https://github.com/AcademySoftwareFoundation/openfx) and keeps its BSD-3-Clause license.
- `src/zgenerator/vendor` is third-party code and keeps its Apache-2.0 license.
- The models, Video Depth Anything Small and DA3METRIC-LARGE, are Apache-2.0. They are not included:
  they are downloaded on first use.
