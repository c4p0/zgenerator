# SPDX-FileCopyrightText: 2026 Hector Capossiello
# SPDX-License-Identifier: AGPL-3.0-only
"""Escena de referencia con Z real. Uso: blender -b --factory-startup -P make_gt.py -- OUT N"""
import math, random, sys
import bpy

out, n = sys.argv[sys.argv.index("--") + 1 :][:2]
n = int(n)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
random.seed(4)


def mat(color, scale, checker=False):
    m = bpy.data.materials.new("m"); m.use_nodes = True
    nt = m.node_tree
    b = next(x for x in nt.nodes if x.type == "BSDF_PRINCIPLED")
    t = nt.nodes.new("ShaderNodeTexChecker" if checker else "ShaderNodeTexNoise")
    t.inputs["Scale"].default_value = scale
    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.inputs[1].default_value = (*color, 1)
    mix.inputs[2].default_value = (*[c * 0.45 for c in color], 1)
    co = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(co.outputs["Object"], t.inputs["Vector"])
    nt.links.new(t.outputs["Fac"], mix.inputs[0])
    nt.links.new(mix.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.6
    return m


def add(op, m, **kw):
    op(**kw); o = bpy.context.object; o.data.materials.append(m); return o


P = bpy.ops.mesh
add(P.primitive_plane_add, mat((0.55, 0.42, 0.3), 1.0, True), size=60, location=(0, 20, 0))
wall = mat((0.7, 0.68, 0.62), 2.0)
add(P.primitive_cube_add, wall, size=1, location=(0, 22, 3)).scale = (40, 0.3, 6)
add(P.primitive_cube_add, wall, size=1, location=(-7, 10, 3)).scale = (0.3, 24, 6)
wood = mat((0.35, 0.18, 0.08), 6.0)
for i in range(3):  # mesas con patas finas
    x, y = (-3.5, 1.5, 4.5)[i], (7, 10, 15)[i]
    add(P.primitive_cube_add, wood, size=1, location=(x, y, 0.75)).scale = (1.8, 1, 0.06)
    for sx in (-0.8, 0.8):
        for sy in (-0.4, 0.4):
            add(P.primitive_cylinder_add, wood, radius=0.035, depth=0.75, location=(x + sx, y + sy, 0.375))
for i in range(12):
    m = mat([random.uniform(0.1, 0.9) for _ in range(3)], random.uniform(2, 8))
    loc = (random.uniform(-5, 6), random.uniform(5, 19), 0)
    s = random.uniform(0.3, 0.9)
    if i % 2:
        bpy.ops.mesh.primitive_monkey_add(size=2 * s, location=(loc[0], loc[1], s), rotation=(0, 0, random.uniform(-1, 1)))
        o = bpy.context.object; o.data.materials.append(m)
        o.modifiers.new("s", "SUBSURF").render_levels = 2
        bpy.ops.object.shade_smooth()
    else:
        add(P.primitive_cube_add, m, size=1, location=(loc[0], loc[1], s), rotation=(0, 0, random.uniform(0, 1.5))).scale = (s, s, 2 * s)
walker = add(P.primitive_uv_sphere_add, mat((0.8, 0.1, 0.1), 5), radius=0.6, location=(-3, 6, 0.6))
walker.keyframe_insert("location", frame=1); walker.location = (3.5, 8, 0.6); walker.keyframe_insert("location", frame=n)

bpy.ops.object.light_add(type="SUN", rotation=(0.8, 0.3, 0.4)); bpy.context.object.data.energy = 3
sc.world = bpy.data.worlds.new("w"); sc.world.use_nodes = True
bg = next(x for x in sc.world.node_tree.nodes if x.type == "BACKGROUND")
bg.inputs[0].default_value = (0.5, 0.65, 0.9, 1); bg.inputs[1].default_value = 0.7

bpy.ops.object.camera_add(location=(-1.5, 0, 1.7), rotation=(math.radians(84), 0, math.radians(-4)))
cam = bpy.context.object; sc.camera = cam; cam.data.lens = 28; cam.data.sensor_width = 36
cam.keyframe_insert("location", frame=1); cam.location = (1.5, 2, 1.6); cam.keyframe_insert("location", frame=n)

sc.frame_start, sc.frame_end = 1, n
r = sc.render; r.engine = "CYCLES"; r.resolution_x, r.resolution_y = 1280, 720; r.resolution_percentage = 100
sc.cycles.samples = 64; sc.cycles.use_denoising = False; sc.cycles.max_bounces = 3
r.use_persistent_data = True
sc.view_layers[0].use_pass_z = True
r.image_settings.file_format = "OPEN_EXR_MULTILAYER"; r.image_settings.color_depth = "32"
r.filepath = out + "/gt.####"
bpy.ops.render.render(animation=True)
