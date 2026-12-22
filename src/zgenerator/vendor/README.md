Third-party code, both Apache-2.0 (see LICENSE in each folder). Only the network is included.

- `video_depth_anything`: github.com/DepthAnything/Video-Depth-Anything @ 4f5ae23172ba60fd7bc11ef671cca678842c7072
- `depth_anything_3`: github.com/ByteDance-Seed/Depth-Anything-3 @ 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4

Changes: relative imports, PyTorch SDPA instead of xformers, and no streaming or multi-view selection.
