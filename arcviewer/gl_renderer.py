"""Hardware-accelerated OpenGL 3.3 (ModernGL) Beat Saber 3D renderer with HDR Bloom, lasers, rings & reflections."""

from __future__ import annotations

from bisect import bisect_left
import math
from typing import Optional

import moderngl
import numpy as np
from PIL import Image

from .colors import Color, WHITE
from .easings import clamp01, quad_out, sine_out
from .engine import (
    BEHIND_CAMERA_TIME,
    MOVE_TIME,
    MapEngine,
    ROTATION_ANIMATION_TIME,
)
from .settings import SettingsManager

NOTE_PARENT_Y = 0.85
WALL_PARENT_Y = 0.10
NEAR_Z = 0.15
FAR_Z = 180.0


def _euler_to_rot_matrix(pitch_deg: float, yaw_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    px, py, pz = math.radians(pitch_deg), math.radians(yaw_deg), math.radians(roll_deg)
    cx, sx = math.cos(px), math.sin(px)
    cy, sy = math.cos(py), math.sin(py)
    cz, sz = math.cos(pz), math.sin(pz)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return ry @ rx @ rz


def _quat_to_rot_matrix(q: tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


def _neon_saber_color(col: Color) -> Color:
    raw_mx = max(col.r, col.g, col.b, 0.0)
    if raw_mx < 0.12:
        # Preserve true dark/black colors without amplifying tiny 8-bit RGB noise into neon hues
        return Color(col.r, col.g, col.b, 1.0).clamped()
    boost = min(1.0, (raw_mx - 0.12) / 0.28)
    mx = max(raw_mx, 1e-4)
    neon_r = min(1.0, (col.r / mx) * 0.92 + 0.08)
    neon_g = min(1.0, (col.g / mx) * 0.92 + 0.08)
    neon_b = min(1.0, (col.b / mx) * 0.92 + 0.08)
    return Color(
        col.r + (neon_r - col.r) * boost,
        col.g + (neon_g - col.g) * boost,
        col.b + (neon_b - col.b) * boost,
        1.0,
    ).clamped()


def _order_face_ccw(verts: np.ndarray, idxs: list[int], norm_out: np.ndarray) -> tuple[int, ...]:
    n = norm_out / max(1e-6, float(np.linalg.norm(norm_out)))
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    u = np.cross(ref, n)
    u /= max(1e-6, float(np.linalg.norm(u)))
    v = np.cross(n, u)
    pts = verts[idxs]
    fc = pts.mean(axis=0)
    rels = pts - fc
    angs = [math.atan2(float(np.dot(r, v)), float(np.dot(r, u))) for r in rels]
    return tuple(i for _, i in sorted(zip(angs, idxs)))


def _triangulate_chamfer_box(h: float = 0.36) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return triangulated (pos [N,3], norm [N,3], kind [N]) for a 24-vert Beat Saber chamfered cube."""
    pts: list[list[float]] = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                pts.append([sx * h, sy * h, sz * 0.5])
                pts.append([sx * h, sy * 0.5, sz * h])
                pts.append([sx * 0.5, sy * h, sz * h])
    verts = np.array(pts, dtype=np.float32)

    def c_idx(sx: float, sy: float, sz: float, comp: int) -> int:
        b = ((1 if sx > 0 else 0) * 4 + (1 if sy > 0 else 0) * 2 + (1 if sz > 0 else 0)) * 3
        return b + comp

    faces: list[tuple[tuple[int, ...], tuple[float, float, float], float]] = []
    for s in (-1.0, 1.0):
        raw = [c_idx(sx, sy, s, 0) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
        nrm = np.array([0.0, 0.0, s], dtype=np.float32)
        faces.append((_order_face_ccw(verts, raw, nrm), (0.0, 0.0, float(s)), 0.0 if s < 0 else 1.0))
        raw = [c_idx(sx, s, sz, 1) for sx in (-1.0, 1.0) for sz in (-1.0, 1.0)]
        nrm = np.array([0.0, s, 0.0], dtype=np.float32)
        faces.append((_order_face_ccw(verts, raw, nrm), (0.0, float(s), 0.0), 1.0))
        raw = [c_idx(s, sy, sz, 2) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
        nrm = np.array([s, 0.0, 0.0], dtype=np.float32)
        faces.append((_order_face_ccw(verts, raw, nrm), (float(s), 0.0, 0.0), 1.0))

    inv_rt2 = 1.0 / math.sqrt(2.0)
    for sy in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            raw = [c_idx(-1.0, sy, sz, 0), c_idx(1.0, sy, sz, 0), c_idx(-1.0, sy, sz, 1), c_idx(1.0, sy, sz, 1)]
            nrm = np.array([0.0, sy * inv_rt2, sz * inv_rt2], dtype=np.float32)
            faces.append((_order_face_ccw(verts, raw, nrm), (float(nrm[0]), float(nrm[1]), float(nrm[2])), 2.0))
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            raw = [c_idx(sx, -1.0, sz, 0), c_idx(sx, 1.0, sz, 0), c_idx(sx, -1.0, sz, 2), c_idx(sx, 1.0, sz, 2)]
            nrm = np.array([sx * inv_rt2, 0.0, sz * inv_rt2], dtype=np.float32)
            faces.append((_order_face_ccw(verts, raw, nrm), (float(nrm[0]), float(nrm[1]), float(nrm[2])), 2.0))
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            raw = [c_idx(sx, sy, -1.0, 1), c_idx(sx, sy, 1.0, 1), c_idx(sx, sy, -1.0, 2), c_idx(sx, sy, 1.0, 2)]
            nrm = np.array([sx * inv_rt2, sy * inv_rt2, 0.0], dtype=np.float32)
            faces.append((_order_face_ccw(verts, raw, nrm), (float(nrm[0]), float(nrm[1]), float(nrm[2])), 2.0))

    inv_rt3 = 1.0 / math.sqrt(3.0)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                raw = [c_idx(sx, sy, sz, 0), c_idx(sx, sy, sz, 1), c_idx(sx, sy, sz, 2)]
                nrm = np.array([sx * inv_rt3, sy * inv_rt3, sz * inv_rt3], dtype=np.float32)
                faces.append((_order_face_ccw(verts, raw, nrm), (float(nrm[0]), float(nrm[1]), float(nrm[2])), 2.0))

    pos_out: list[np.ndarray] = []
    nrm_out: list[tuple[float, float, float]] = []
    kind_out: list[float] = []
    for idx_t, nrm, kind in faces:
        for k in range(1, len(idx_t) - 1):
            for vi in (idx_t[0], idx_t[k], idx_t[k + 1]):
                pos_out.append(verts[vi])
                nrm_out.append(nrm)
                kind_out.append(kind)

    # Recessed front panel quad (kind = 3.0)
    inset = [
        np.array([-0.31, -0.31, -0.5015], dtype=np.float32),
        np.array([0.31, -0.31, -0.5015], dtype=np.float32),
        np.array([0.31, 0.31, -0.5015], dtype=np.float32),
        np.array([-0.31, 0.31, -0.5015], dtype=np.float32),
    ]
    for vi in (0, 1, 2, 0, 2, 3):
        pos_out.append(inset[vi])
        nrm_out.append((0.0, 0.0, -1.0))
        kind_out.append(3.0)

    return (
        np.array(pos_out, dtype=np.float32),
        np.array(nrm_out, dtype=np.float32),
        np.array(kind_out, dtype=np.float32),
    )


def _triangulate_unit_box() -> tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [
            [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    faces = [
        ((0, 1, 2, 3), (0.0, 0.0, -1.0)),
        ((5, 4, 7, 6), (0.0, 0.0, 1.0)),
        ((4, 0, 3, 7), (-1.0, 0.0, 0.0)),
        ((1, 5, 6, 2), (1.0, 0.0, 0.0)),
        ((3, 2, 6, 7), (0.0, 1.0, 0.0)),
        ((4, 5, 1, 0), (0.0, -1.0, 0.0)),
    ]
    p_l, n_l = [], []
    for idx_t, nrm in faces:
        for k in (1, 2):
            for vi in (idx_t[0], idx_t[k], idx_t[k + 1]):
                p_l.append(v[vi])
                n_l.append(nrm)
    return np.array(p_l, dtype=np.float32), np.array(n_l, dtype=np.float32)


def _triangulate_octahedron() -> tuple[np.ndarray, np.ndarray]:
    ov = np.array(
        [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    ) * 0.22
    of = [
        ((0, 4, 3), (0.577, 0.577, -0.577)), ((0, 2, 4), (-0.577, 0.577, -0.577)),
        ((0, 3, 5), (0.577, 0.577, 0.577)), ((0, 5, 2), (-0.577, 0.577, 0.577)),
        ((1, 3, 4), (0.577, -0.577, -0.577)), ((1, 4, 2), (-0.577, -0.577, -0.577)),
        ((1, 5, 3), (0.577, -0.577, 0.577)), ((1, 2, 5), (-0.577, -0.577, 0.577)),
    ]
    p_l, n_l = [], []
    for idx_t, nrm in of:
        for vi in idx_t:
            p_l.append(ov[vi])
            n_l.append(nrm)
    return np.array(p_l, dtype=np.float32), np.array(n_l, dtype=np.float32)


_CHAMFER_POS, _CHAMFER_NORM, _CHAMFER_KIND = _triangulate_chamfer_box(0.36)
_BOX_POS, _BOX_NORM = _triangulate_unit_box()
_OCTA_POS, _OCTA_NORM = _triangulate_octahedron()

# Chevron, Dot & Chain Slit local triangles on front face (separate Z planes prevent halo/core Z-fighting)
_CHEVRON_TRIS = np.array(
    [
        [-0.24, 0.24, -0.5065], [0.00, 0.20, -0.5065], [0.00, 0.05, -0.5065],
        [0.00, 0.20, -0.5065], [0.24, 0.24, -0.5065], [0.00, 0.05, -0.5065],
    ],
    dtype=np.float32,
)
_CHEVRON_HALO_TRIS = _CHEVRON_TRIS.copy()
_CHEVRON_HALO_TRIS[:, 2] = -0.5038
_CHAIN_CHEVRON_TRIS = _CHEVRON_TRIS.copy()
_CHAIN_CHEVRON_TRIS[:, 1] = (_CHAIN_CHEVRON_TRIS[:, 1] - 0.14) * 0.72
_CHAIN_CHEVRON_HALO_TRIS = _CHAIN_CHEVRON_TRIS.copy()
_CHAIN_CHEVRON_HALO_TRIS[:, 2] = -0.5038

_DOT_TRIS = []
for _k in range(12):
    a0 = _k * math.pi / 6.0
    a1 = (_k + 1) * math.pi / 6.0
    _DOT_TRIS.extend([
        [0.0, 0.0, -0.5065],
        [0.125 * math.cos(a0), 0.125 * math.sin(a0), -0.5065],
        [0.125 * math.cos(a1), 0.125 * math.sin(a1), -0.5065],
    ])
_DOT_TRIS_ARR = np.array(_DOT_TRIS, dtype=np.float32)
_DOT_HALO_ARR = _DOT_TRIS_ARR.copy()
_DOT_HALO_ARR[:, 2] = -0.5038

_SLIT_TRIS = np.array(
    [
        [-0.20, 0.055, -0.5065], [0.20, 0.055, -0.5065], [0.20, -0.055, -0.5065],
        [-0.20, 0.055, -0.5065], [0.20, -0.055, -0.5065], [-0.20, -0.055, -0.5065],
    ],
    dtype=np.float32,
)
_SLIT_HALO_TRIS = _SLIT_TRIS.copy()
_SLIT_HALO_TRIS[:, 2] = -0.5038


# ---------------------------------------------------------------------------
# GLSL Shaders (330 Core)
# ---------------------------------------------------------------------------

_SKY_VERT = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 1.0, 1.0);
}
"""

_SKY_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform vec3 u_back_col;
uniform vec3 u_center_col;
uniform vec3 u_ring_col;
uniform float u_ambient;
uniform float u_glow;
uniform float u_pitch_rad;
uniform float u_tan_half_fov;
uniform float u_aspect;
void main() {
    float ny = (v_uv.y * 2.0 - 1.0) * u_tan_half_fov;
    float nx = (v_uv.x * 2.0 - 1.0) * u_tan_half_fov * u_aspect;
    float elev = ny - u_pitch_rad;
    float h_band = exp(-pow(elev * 2.2, 2.0));
    float sky_grad = exp(-max(0.0, elev) * 1.45);
    float center_glow = exp(-(nx * nx * 1.35 + pow((elev - 0.06) * 2.6, 2.0)));
    float upper_fade = clamp(-elev * 1.6, 0.0, 1.0);

    vec3 ambient_stage = mix(vec3(0.022, 0.032, 0.062), vec3(0.045, 0.058, 0.105), sky_grad) + u_ambient * vec3(0.06, 0.07, 0.09);
    vec3 haze = u_back_col * (0.48 * h_band + 0.16 * sky_grad) * (0.35 + 0.65 * u_glow)
              + u_center_col * center_glow * (0.52 * u_glow + 0.12)
              + u_ring_col * h_band * (0.24 * u_glow + 0.05);
    vec3 ground = mix(ambient_stage + haze, vec3(0.012, 0.018, 0.034) + u_back_col * 0.08, upper_fade);
    fragColor = vec4(ground, 1.0);
}
"""

_MESH_VERT = """
#version 330 core
in vec3 in_pos;
in vec3 in_norm;
in float in_kind;

uniform mat4 u_vp;
uniform vec3 u_cam_pos;
uniform float u_clip_y_sign; // 0 = off, +1 = keep y>=0, -1 = keep y<=0 (reflection)

// Per-instance or per-object transforms via uniforms (fast small batches) or vertex attributes:
in vec4 i_row0;
in vec4 i_row1;
in vec4 i_row2;
in vec4 i_color;    // rgb = saber/base color, a = alpha or refl dim
in float i_emissive; // 0 = lit metallic Beat Saber cube/arch, >0 = HDR additive/emissive

out vec3 v_world_pos;
out vec3 v_norm;
out float v_kind;
out vec4 v_color;
out float v_emissive;

void main() {
    mat4 model = mat4(
        vec4(i_row0.x, i_row1.x, i_row2.x, 0.0),
        vec4(i_row0.y, i_row1.y, i_row2.y, 0.0),
        vec4(i_row0.z, i_row1.z, i_row2.z, 0.0),
        vec4(i_row0.w, i_row1.w, i_row2.w, 1.0)
    );
    vec4 wp = model * vec4(in_pos, 1.0);
    if (u_clip_y_sign < -0.5) {
        // Mirror around y = 0.0 for floor reflection
        wp.y = -wp.y;
    }
    v_world_pos = wp.xyz;
    // Proper normal matrix using linear 3x3 (handle non-uniform scale cleanly)
    mat3 lin = mat3(model);
    mat3 inv_lin_t = transpose(inverse(lin));
    vec3 wn = normalize(inv_lin_t * in_norm);
    if (u_clip_y_sign < -0.5) {
        wn.y = -wn.y;
    }
    v_norm = wn;
    v_kind = in_kind;
    v_color = i_color;
    v_emissive = i_emissive;
    gl_Position = u_vp * wp;
}
"""

_MESH_FRAG = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_norm;
in float v_kind;
in vec4 v_color;
in float v_emissive;

out vec4 fragColor;

uniform vec3 u_cam_pos;
uniform vec3 u_fog_col;
uniform float u_fog_density;
uniform float u_is_reflection;

void main() {
    if (u_is_reflection > 0.5 && v_world_pos.y > 0.005) {
        discard;
    }
    float dist = length(v_world_pos - u_cam_pos);
    float fog = 1.0 - exp(-dist * u_fog_density);
    vec3 rgb;
    float alpha = v_color.a;

    if (v_emissive > 0.01) {
        // Pure glowing neon / chevron / saber blade / laser strip (triggers HDR bloom!)
        rgb = v_color.rgb * v_emissive;
    } else {
        vec3 N = normalize(v_norm);
        vec3 V = normalize(u_cam_pos - v_world_pos);
        vec3 L1 = normalize(vec3(0.08, 0.85, -0.52));
        vec3 H1 = normalize(L1 + V);
        float ndotl = max(dot(N, L1), 0.0);
        float spec = pow(max(dot(N, H1), 0.0), 28.0);
        float rim = pow(1.0 - max(dot(N, V), 0.0), 2.4);

        vec3 base = v_color.rgb;
        if (v_kind < -0.5) {
            // Glossy architectural ring / pylon / floor / bomb dark metal
            rgb = base * (0.28 + 0.62 * ndotl) + vec3(0.16, 0.20, 0.28) * spec + base * rim * 0.35;
        } else if (v_kind < 0.5) {
            // Cube front outer bezel groove (darker saturated frame around inner glossy panel)
            rgb = base * (0.42 + 0.14 * ndotl) + base * rim * 0.18;
        } else if (v_kind < 1.5) {
            // Cube sides/top/back
            rgb = base * (0.48 + 0.38 * ndotl) + vec3(0.28) * spec * base + base * rim * 0.22;
        } else if (v_kind < 2.5) {
            // Chamfered bevel & corner caps -> glossy Beat Saber specular rim catch
            rgb = base * (0.60 + 0.32 * ndotl + 0.35 * rim) + (base * 0.55 + vec3(0.45)) * spec * 0.85;
        } else {
            // Recessed inner front panel -> rich ruby/sapphire with glossy sheen matching reference
            float vgrad = clamp((v_world_pos.y - floor(v_world_pos.y)) * 0.18 + 0.68, 0.60, 0.92);
            rgb = base * (0.62 * vgrad + 0.16 * ndotl) + base * spec * 0.34;
        }
        rgb = mix(rgb, u_fog_col * 0.55, clamp(fog * 0.45, 0.0, 0.55));
    }

    if (u_is_reflection > 0.5) {
        float height_fade = clamp(1.0 - (-v_world_pos.y) * 0.18, 0.08, 0.75);
        rgb *= 0.40 * height_fade;
        alpha *= 0.65;
    } else if (v_emissive > 0.01) {
        rgb = mix(rgb, u_fog_col, clamp(fog * 0.18, 0.0, 0.25));
    }
    fragColor = vec4(rgb, alpha);
}
"""

_LINE_RIBBON_VERT = """
#version 330 core
in vec3 in_pos;
in vec4 in_color;
in float in_soft; // 0 = solid/core, >0 = cross-section coordinate (-1..+1) for soft volumetric laser beam

uniform mat4 u_vp;
out vec4 v_color;
out float v_soft;

void main() {
    v_color = in_color;
    v_soft = in_soft;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

_LINE_RIBBON_FRAG = """
#version 330 core
in vec4 v_color;
in float v_soft;
out vec4 fragColor;

void main() {
    float a = v_color.a;
    vec3 col = v_color.rgb;
        if (abs(v_soft) <= 1.5) {
        // Smooth volumetric laser beam falloff across cross section with HDR core
        float core = exp(-pow(v_soft * 2.4, 2.0));
        float outer = exp(-pow(v_soft * 1.15, 2.0));
        col = mix(col, vec3(1.0), core * 0.65) * (0.75 * outer + 1.85 * core);
        a *= outer;
    }
    fragColor = vec4(col, a);
}
"""

_QUAD_VERT = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_BRIGHT_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
uniform float u_threshold;
void main() {
    vec3 c = texture(u_tex, v_uv).rgb;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float soft = clamp((lum - u_threshold) / max(0.01, 0.45), 0.0, 1.0);
    fragColor = vec4(c * soft, 1.0);
}
"""

_BLUR_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
uniform vec2 u_dir;
void main() {
    // 9-tap separable Gaussian blur
    float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 res = texture(u_tex, v_uv).rgb * w[0];
    for (int i = 1; i < 5; ++i) {
        vec2 off = u_dir * float(i);
        res += texture(u_tex, v_uv + off).rgb * w[i];
        res += texture(u_tex, v_uv - off).rgb * w[i];
    }
    fragColor = vec4(res, 1.0);
}
"""

_COMPOSITE_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform float u_bloom_intensity;
void main() {
    // Flip Y cleanly on GPU so fbo.read() yields top-down PIL row order with zero CPU copy flip!
    vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
    vec3 hdr = texture(u_scene, uv).rgb + texture(u_bloom, uv).rgb * u_bloom_intensity;
    // Smooth ACES-ish filmic tone mapping preserving vibrant Beat Saber neon saturation
    vec3 x = max(hdr, 0.0);
    vec3 mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    mapped = clamp(mapped, 0.0, 1.0);
    // Subtle sRGB lift for crisp contrast on dark monitor backgrounds
    mapped = pow(mapped, vec3(0.92));
    fragColor = vec4(mapped, 1.0);
}
"""


def _instance_row_tuple(pos: tuple[float, float, float], scale: tuple[float, float, float], rot_mat: Optional[np.ndarray],
                       rgba: tuple[float, float, float, float], emissive: float) -> tuple:
    sx, sy, sz = scale
    px, py, pz = pos
    if rot_mat is None:
        return (
            sx, 0.0, 0.0, px,
            0.0, sy, 0.0, py,
            0.0, 0.0, sz, pz,
            rgba[0], rgba[1], rgba[2], rgba[3],
            emissive,
        )
    r00, r01, r02 = float(rot_mat[0, 0]), float(rot_mat[0, 1]), float(rot_mat[0, 2])
    r10, r11, r12 = float(rot_mat[1, 0]), float(rot_mat[1, 1]), float(rot_mat[1, 2])
    r20, r21, r22 = float(rot_mat[2, 0]), float(rot_mat[2, 1]), float(rot_mat[2, 2])
    return (
        r00 * sx, r01 * sy, r02 * sz, px,
        r10 * sx, r11 * sy, r12 * sz, py,
        r20 * sx, r21 * sy, r22 * sz, pz,
        rgba[0], rgba[1], rgba[2], rgba[3],
        emissive,
    )


def _beam_quad_verts(p0: np.ndarray, p1: np.ndarray, cam_pos: np.ndarray, half_w: float,
                     rgba: tuple[float, float, float, float]) -> list[tuple]:
    """Build camera-facing soft volumetric beam quad between p0 and p1."""
    d = p1 - p0
    mid = (p0 + p1) * 0.5
    to_cam = cam_pos - mid
    side = np.cross(d, to_cam)
    slen = float(np.linalg.norm(side))
    if slen < 1e-5:
        side = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        side /= slen
    off = side * half_w
    a0 = p0 - off
    a1 = p0 + off
    b0 = p1 - off
    b1 = p1 + off
    r, g, b, a = rgba
    return [
        (float(a0[0]), float(a0[1]), float(a0[2]), r, g, b, a, -1.0),
        (float(a1[0]), float(a1[1]), float(a1[2]), r, g, b, a, 1.0),
        (float(b1[0]), float(b1[1]), float(b1[2]), r, g, b, a * 0.7, 1.0),
        (float(a0[0]), float(a0[1]), float(a0[2]), r, g, b, a, -1.0),
        (float(b1[0]), float(b1[1]), float(b1[2]), r, g, b, a * 0.7, 1.0),
        (float(b0[0]), float(b0[1]), float(b0[2]), r, g, b, a * 0.7, -1.0),
    ]


class GLSceneRenderer:
    """OpenGL 3.3 Core renderer with HDR Bloom, volumetric lasers, 3D rings & floor reflections."""

    def __init__(self, settings: SettingsManager):
        self.settings = settings
        self.ctx = moderngl.create_standalone_context()
        self.ctx.enable(moderngl.DEPTH_TEST)

        self._left_laser_angle = 0.0
        self._right_laser_angle = 0.0
        self._last_time = 0.0

        # Programs
        self._sky_prog = self.ctx.program(vertex_shader=_SKY_VERT, fragment_shader=_SKY_FRAG)
        self._mesh_prog = self.ctx.program(vertex_shader=_MESH_VERT, fragment_shader=_MESH_FRAG)
        self._ribbon_prog = self.ctx.program(vertex_shader=_LINE_RIBBON_VERT, fragment_shader=_LINE_RIBBON_FRAG)
        self._bright_prog = self.ctx.program(vertex_shader=_QUAD_VERT, fragment_shader=_BRIGHT_FRAG)
        self._blur_prog = self.ctx.program(vertex_shader=_QUAD_VERT, fragment_shader=_BLUR_FRAG)
        self._comp_prog = self.ctx.program(vertex_shader=_QUAD_VERT, fragment_shader=_COMPOSITE_FRAG)

        # Fullscreen quad
        quad_pts = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0], dtype=np.float32)
        self._quad_vbo = self.ctx.buffer(quad_pts.tobytes())
        self._sky_vao = self.ctx.simple_vertex_array(self._sky_prog, self._quad_vbo, "in_pos")
        self._bright_vao = self.ctx.simple_vertex_array(self._bright_prog, self._quad_vbo, "in_pos")
        self._blur_vao = self.ctx.simple_vertex_array(self._blur_prog, self._quad_vbo, "in_pos")
        self._comp_vao = self.ctx.simple_vertex_array(self._comp_prog, self._quad_vbo, "in_pos")

        # Shared mesh geometry + dynamic instance buffer
        self._inst_vbo = self.ctx.buffer(reserve=4096 * 17 * 4, dynamic=True)
        self._chamfer_vao = self._make_instanced_vao(_CHAMFER_POS, _CHAMFER_NORM, _CHAMFER_KIND)
        self._box_vao = self._make_instanced_vao(_BOX_POS, _BOX_NORM, np.full(len(_BOX_POS), -1.0, dtype=np.float32))
        self._octa_vao = self._make_instanced_vao(_OCTA_POS, _OCTA_NORM, np.full(len(_OCTA_POS), -1.0, dtype=np.float32))
        self._chev_vao = self._make_instanced_vao(_CHEVRON_TRIS, np.tile([0.0, 0.0, -1.0], (len(_CHEVRON_TRIS), 1)).astype(np.float32), np.zeros(len(_CHEVRON_TRIS), dtype=np.float32))
        self._chev_halo_vao = self._make_instanced_vao(_CHEVRON_HALO_TRIS, np.tile([0.0, 0.0, -1.0], (len(_CHEVRON_HALO_TRIS), 1)).astype(np.float32), np.zeros(len(_CHEVRON_HALO_TRIS), dtype=np.float32))
        self._chain_chev_vao = self._make_instanced_vao(_CHAIN_CHEVRON_TRIS, np.tile([0.0, 0.0, -1.0], (len(_CHAIN_CHEVRON_TRIS), 1)).astype(np.float32), np.zeros(len(_CHAIN_CHEVRON_TRIS), dtype=np.float32))
        self._chain_chev_halo_vao = self._make_instanced_vao(_CHAIN_CHEVRON_HALO_TRIS, np.tile([0.0, 0.0, -1.0], (len(_CHAIN_CHEVRON_HALO_TRIS), 1)).astype(np.float32), np.zeros(len(_CHAIN_CHEVRON_HALO_TRIS), dtype=np.float32))
        self._dot_vao = self._make_instanced_vao(_DOT_TRIS_ARR, np.tile([0.0, 0.0, -1.0], (len(_DOT_TRIS_ARR), 1)).astype(np.float32), np.zeros(len(_DOT_TRIS_ARR), dtype=np.float32))
        self._dot_halo_vao = self._make_instanced_vao(_DOT_HALO_ARR, np.tile([0.0, 0.0, -1.0], (len(_DOT_HALO_ARR), 1)).astype(np.float32), np.zeros(len(_DOT_HALO_ARR), dtype=np.float32))
        self._slit_vao = self._make_instanced_vao(_SLIT_TRIS, np.tile([0.0, 0.0, -1.0], (len(_SLIT_TRIS), 1)).astype(np.float32), np.zeros(len(_SLIT_TRIS), dtype=np.float32))
        self._slit_halo_vao = self._make_instanced_vao(_SLIT_HALO_TRIS, np.tile([0.0, 0.0, -1.0], (len(_SLIT_HALO_TRIS), 1)).astype(np.float32), np.zeros(len(_SLIT_HALO_TRIS), dtype=np.float32))

        # Dynamic ribbon/laser/arc/trail geometry buffer (vec3 pos, vec4 col, float soft)
        self._ribbon_vbo = self.ctx.buffer(reserve=65536 * 8 * 4, dynamic=True)
        self._ribbon_vao = self.ctx.vertex_array(
            self._ribbon_prog,
            [(self._ribbon_vbo, "3f 4f 1f", "in_pos", "in_color", "in_soft")],
        )

        # Framebuffers (resized lazily)
        self._fbo_w = 0
        self._fbo_h = 0
        self._hdr_tex = None
        self._depth_rb = None
        self._hdr_fbo = None
        self._bloom_tex = [None, None]
        self._bloom_fbo = [None, None]
        self._out_tex = None
        self._out_fbo = None

    def _make_instanced_vao(self, pos: np.ndarray, norm: np.ndarray, kind: np.ndarray) -> tuple[moderngl.VertexArray, int]:
        v_data = np.column_stack([pos, norm, kind]).astype(np.float32)
        geom_vbo = self.ctx.buffer(v_data.tobytes())
        vao = self.ctx.vertex_array(
            self._mesh_prog,
            [
                (geom_vbo, "3f 3f 1f", "in_pos", "in_norm", "in_kind"),
                (self._inst_vbo, "4f 4f 4f 4f 1f /i", "i_row0", "i_row1", "i_row2", "i_color", "i_emissive"),
            ],
        )
        return vao, len(pos)

    def _ensure_fbos(self, w: int, h: int) -> None:
        if self._fbo_w == w and self._fbo_h == h:
            return
        self._release_fbos()
        self._fbo_w, self._fbo_h = w, h

        self._hdr_tex = self.ctx.texture((w, h), 4, dtype="f2")
        self._hdr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._hdr_tex.repeat_x = False
        self._hdr_tex.repeat_y = False
        self._depth_rb = self.ctx.depth_renderbuffer((w, h))
        self._hdr_fbo = self.ctx.framebuffer(color_attachments=[self._hdr_tex], depth_attachment=self._depth_rb)

        bw, bh = max(64, w // 2), max(64, h // 2)
        for idx in range(2):
            tex = self.ctx.texture((bw, bh), 4, dtype="f2")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            self._bloom_tex[idx] = tex
            self._bloom_fbo[idx] = self.ctx.framebuffer(color_attachments=[tex])

        self._out_tex = self.ctx.texture((w, h), 3, dtype="f1")
        self._out_fbo = self.ctx.framebuffer(color_attachments=[self._out_tex])

    def _release_fbos(self) -> None:
        for obj in (self._hdr_fbo, self._hdr_tex, self._depth_rb, *self._bloom_fbo, *self._bloom_tex, self._out_fbo, self._out_tex):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        self._hdr_fbo = self._hdr_tex = self._depth_rb = None
        self._bloom_tex = [None, None]
        self._bloom_fbo = [None, None]
        self._out_tex = self._out_fbo = None

    def release(self) -> None:
        self._release_fbos()
        try:
            self.ctx.release()
        except Exception:
            pass

    def _draw_instanced(self, vao_pair: tuple[moderngl.VertexArray, int], rows: list[tuple]) -> None:
        if not rows:
            return
        arr = np.asarray(rows, dtype=np.float32)
        need = arr.nbytes
        if need > self._inst_vbo.size:
            self._inst_vbo.orphan(need * 2)
        self._inst_vbo.write(arr.tobytes())
        vao, vcount = vao_pair
        vao.render(moderngl.TRIANGLES, vertices=vcount, instances=len(rows))

    def _draw_ribbons(self, verts: list[tuple]) -> None:
        if not verts:
            return
        arr = np.asarray(verts, dtype=np.float32)
        need = arr.nbytes
        if need > self._ribbon_vbo.size:
            self._ribbon_vbo.orphan(need * 2)
        self._ribbon_vbo.write(arr.tobytes())
        self._ribbon_vao.render(moderngl.TRIANGLES, vertices=len(verts))

    def _build_vp(self, cam_pos: list[float], pitch: float, yaw: float, fov_deg: float, aspect: float) -> np.ndarray:
        """Build combined View-Projection (row-major -> uploaded column-major .T) matching Beat Saber +Z forward."""
        rot_world_to_cam = _euler_to_rot_matrix(pitch, yaw).T
        tx, ty, tz = -float(cam_pos[0]), -float(cam_pos[1]), -float(cam_pos[2])
        rx = rot_world_to_cam
        view = np.array(
            [
                [rx[0, 0], rx[0, 1], rx[0, 2], rx[0, 0] * tx + rx[0, 1] * ty + rx[0, 2] * tz],
                [rx[1, 0], rx[1, 1], rx[1, 2], rx[1, 0] * tx + rx[1, 1] * ty + rx[1, 2] * tz],
                [rx[2, 0], rx[2, 1], rx[2, 2], rx[2, 0] * tx + rx[2, 1] * ty + rx[2, 2] * tz],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        t = math.tan(math.radians(fov_deg) * 0.5)
        f_y = 1.0 / max(1e-4, t)
        f_x = f_y / max(1e-4, aspect)
        a_d = (FAR_Z + NEAR_Z) / (FAR_Z - NEAR_Z)
        b_d = -(2.0 * FAR_Z * NEAR_Z) / (FAR_Z - NEAR_Z)
        proj = np.array(
            [
                [f_x, 0.0, 0.0, 0.0],
                [0.0, f_y, 0.0, 0.0],
                [0.0, 0.0, a_d, b_d],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        return proj @ view

    def render(self, engine: MapEngine, camera, width: int, height: int) -> Image.Image:
        rw = max(160, int(width))
        rh = max(120, int(height))
        render_scale = max(0.5, min(1.0, self.settings.get_float("renderscale", 1.0)))
        gw = max(160, int(rw * render_scale))
        gh = max(120, int(rh * render_scale))
        self._ensure_fbos(gw, gh)

        lights = engine.evaluate_lights()
        dt = engine.current_time - self._last_time
        self._last_time = engine.current_time
        if abs(dt) < 0.25:
            self._left_laser_angle = (self._left_laser_angle + lights.left_laser_speed * dt) % 360.0
            self._right_laser_angle = (self._right_laser_angle - lights.right_laser_speed * dt) % 360.0

        ambient = max(0.0, min(1.0, self.settings.get_float("ambientlightbrightness", 0.0)))
        glow_b = max(0.0, min(2.0, self.settings.get_float("lightglowbrightness", 1.0)))

        # Fallback ambient stage light so rings, portals & sky remain expressive across calm/fade tails
        def eff_col(c: Color, min_a: float = 0.16) -> tuple[float, float, float, float]:
            a = max(min_a, c.a)
            return (c.r, c.g, c.b, a)

        def sky_term(c: Color, fallback: Color, min_a: float = 0.18) -> tuple[float, float, float]:
            src = c if c.a > 0.02 else fallback
            a = max(min_a, src.a)
            return (src.r * a, src.g * a, src.b * a)

        back_c = sky_term(lights.back_lasers, engine.colors.light_1, 0.22)
        cen_c = sky_term(lights.center_lights, engine.colors.light_2, 0.26)
        ring_c = sky_term(lights.rings, engine.colors.light_2, 0.22)
        fog_rgb = (
            0.04 + back_c[0] * 0.32 * glow_b + cen_c[0] * 0.22 * glow_b,
            0.05 + back_c[1] * 0.32 * glow_b + cen_c[1] * 0.22 * glow_b,
            0.09 + back_c[2] * 0.38 * glow_b + cen_c[2] * 0.28 * glow_b,
        )

        aspect = float(gw) / float(max(1, gh))
        vp = self._build_vp(camera.pos, camera.pitch, camera.yaw, camera.fov, aspect)
        cam_pos_np = np.array(camera.pos, dtype=np.float32)

        # Collect world stage & object instances
        stage_boxes: list[tuple] = []
        stage_glow: list[tuple] = []
        ring_boxes: list[tuple] = []
        ring_glow: list[tuple] = []
        cubes: list[tuple] = []
        simple_cubes: list[tuple] = []
        chevrons: list[tuple] = []
        chev_halos: list[tuple] = []
        chain_chevs: list[tuple] = []
        chain_chev_halos: list[tuple] = []
        dots: list[tuple] = []
        dot_halos: list[tuple] = []
        slits: list[tuple] = []
        slit_halos: list[tuple] = []
        bombs: list[tuple] = []
        wall_boxes: list[tuple] = []
        add_ribbons: list[tuple] = []

        env_name = engine.difficulty.environment_name if engine.difficulty else "DefaultEnvironment"
        is_triangle_env = "Triangle" in env_name
        is_mirror_env = ("Mirror" in env_name) or ("Default" in env_name) or ("Nice" in env_name)

        # --- Stage architecture (side pylons, horizon tower, cut-plane bar, rings) ---
        dark_metal = (0.14, 0.16, 0.22, 1.0)
        # Left & right emitter trusses flanking the track
        for side in (-1.0, 1.0):
            for kz in (22.0, 31.0, 40.0, 49.0):
                px = side * (4.6 + 0.35 * ((kz - 22.0) / 9.0))
                stage_boxes.append(_instance_row_tuple((px, 1.6, kz), (0.38, 6.2, 0.38), None, dark_metal, 0.0))
                stage_boxes.append(_instance_row_tuple((px, -0.35, kz), (0.95, 0.55, 1.25), None, (0.12, 0.14, 0.19, 1.0), 0.0))
        # Distant center gateway pillars & glowing chevron portal
        cc_src = lights.center_lights if lights.center_lights.a > 0.02 else engine.colors.light_2
        cc_eff = eff_col(cc_src, 0.22)
        cen_em = 0.55 + 2.1 * cc_eff[3] * glow_b
        for sx in (-1.0, 1.0):
            stage_boxes.append(_instance_row_tuple((sx * 2.8, 5.2, 54.0), (0.48, 12.5, 0.48), None, dark_metal, 0.0))
            stage_glow.append(_instance_row_tuple((sx * 2.3, 5.2, 53.6), (0.12, 11.5, 0.12), None, (cc_eff[0], cc_eff[1], cc_eff[2], 1.0), cen_em))
            # Top angled horizon chevron arms
            ang_ch = sx * 38.0
            rc = math.radians(ang_ch)
            rm_ch = np.array([[math.cos(rc), -math.sin(rc), 0.0], [math.sin(rc), math.cos(rc), 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            stage_glow.append(_instance_row_tuple((sx * 2.0, 10.6, 53.5), (0.14, 5.2, 0.14), rm_ch, (cc_eff[0], cc_eff[1], cc_eff[2], 1.0), cen_em * 1.15))

        # Rotating & zooming Beat Saber 3D Rings (with smooth per-ring wave stagger + subtle idle drift)
        base_rot_off = 0.0 if is_triangle_env else 45.0
        idle_drift = math.sin(engine.current_time * 0.45) * 4.0
        r_src = lights.rings if lights.rings.a > 0.02 else engine.colors.light_2
        r_eff = eff_col(r_src, 0.24)
        r_em = 0.45 + 1.85 * r_eff[3] * glow_b
        r_rots = lights.ring_rotations if len(lights.ring_rotations) >= 7 else (lights.ring_rotation,) * 7
        r_zooms = lights.ring_zooms if len(lights.ring_zooms) >= 7 else (lights.ring_zoom,) * 7
        for idx_r, rz in enumerate((14.0, 20.0, 26.0, 32.0, 38.0, 44.0, 50.0)):
            ang_deg = base_rot_off + r_rots[idx_r] + idx_r * 6.0 + idle_drift * (1.0 + 0.08 * idx_r)
            ring_rad = 8.4 - r_zooms[idx_r] * 1.85
            ring_span = ring_rad * 2.08
            cy_r = 1.65
            if is_triangle_env:
                sides_angles = (0.0, 120.0, 240.0)
                arm_len = ring_rad * 1.85
            else:
                sides_angles = (0.0, 90.0, 180.0, 270.0)
                arm_len = ring_span
            for side_a in sides_angles:
                sr = math.radians(side_a + ang_deg)
                nx, ny = math.cos(sr), math.sin(sr)
                # Beam position & orientation perpendicular to radial normal
                bx = nx * ring_rad
                by = cy_r + ny * ring_rad
                cr, sr_sin = math.cos(sr), math.sin(sr)
                b_rot = np.array([[cr, -sr_sin, 0.0], [sr_sin, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
                ring_boxes.append(_instance_row_tuple((bx, by, rz), (0.36, arm_len, 0.42), b_rot, (0.13, 0.15, 0.21, 1.0), 0.0))
                # Inner neon strip facing center
                ring_glow.append(_instance_row_tuple((bx - nx * 0.20, by - ny * 0.20, rz), (0.07, arm_len * 0.94, 0.12), b_rot, (r_eff[0], r_eff[1], r_eff[2], 1.0), r_em))

        # Runway rails & dividers + cut-plane laser line
        rail_src = lights.center_lights if lights.center_lights.a > 0.05 else lights.rings
        rail_a = max(0.30, rail_src.a)
        rail_em = 0.65 + 1.25 * rail_a * glow_b
        rail_rgb = (rail_src.r, rail_src.g, rail_src.b, 1.0) if rail_src.a > 0.02 else (0.24, 0.52, 0.92, 1.0)
        for lx in (-1.27, 1.27):
            stage_glow.append(_instance_row_tuple((lx, 0.02, 23.0), (0.032, 0.024, 52.0), None, rail_rgb, rail_em))
        for lx in (-0.6, 0.0, 0.6):
            stage_boxes.append(_instance_row_tuple((lx, 0.006, 22.0), (0.012, 0.006, 48.0), None, (0.24, 0.28, 0.40, 1.0), 0.0))
        stage_glow.append(_instance_row_tuple((0.0, 0.012, engine.cut_plane_pos), (2.54, 0.008, 0.014), None, (0.88, 0.94, 1.0, 1.0), 1.45))

        # --- Volumetric Rotating Side Lasers & Back Lasers ---
        for side, lcol, ang in ((-1.0, lights.left_lasers, self._left_laser_angle), (1.0, lights.right_lasers, self._right_laser_angle)):
            if lcol.a > 0.015:
                la = min(1.0, lcol.a * (0.65 + 0.65 * glow_b))
                l_rgba = (min(2.0, lcol.r * 1.35), min(2.0, lcol.g * 1.35), min(2.0, lcol.b * 1.35), la * 0.85)
                for k in range(5):
                    a_rad = math.radians(ang + k * 19.0)
                    bx = side * (4.7 + 0.35 * k)
                    by = -0.3
                    bz = 22.0 + k * 7.0
                    tx = bx + math.sin(a_rad) * 26.0 * (-side)
                    ty = by + abs(math.cos(a_rad)) * 30.0 + 7.0
                    tz = bz + 4.0 + k * 1.2
                    p0 = np.array([bx, by, bz], dtype=np.float32)
                    p1 = np.array([tx, ty, tz], dtype=np.float32)
                    add_ribbons.extend(_beam_quad_verts(p0, p1, cam_pos_np, 0.30, l_rgba))

        if lights.back_lasers.a > 0.015:
            ba = min(1.0, lights.back_lasers.a * (0.60 + 0.60 * glow_b))
            b_rgba = (min(2.0, lights.back_lasers.r * 1.35), min(2.0, lights.back_lasers.g * 1.35), min(2.0, lights.back_lasers.b * 1.35), ba * 0.78)
            for i in range(-4, 5):
                p0 = np.array([i * 1.5, -0.5, 58.0], dtype=np.float32)
                p1 = np.array([i * 5.2, 22.0, 66.0], dtype=np.float32)
                add_ribbons.extend(_beam_quad_verts(p0, p1, cam_pos_np, 0.42, b_rgba))

        # --- Gameplay Objects (Notes, Bombs, Chain Links, Arcs, Walls) ---
        if engine.difficulty is not None:
            cur_t = engine.current_time
            do_move = self.settings.get_bool("moveanimations", True)
            do_rot = self.settings.get_bool("rotateanimations", True)
            do_flip = self.settings.get_bool("flipanimations", True)
            use_chroma = self.settings.get_bool("chromaobjectcolors", True)
            note_size = max(0.5, min(1.0, self.settings.get_float("notesize", 1.0)))
            simple_notes = self.settings.get_bool("simplenotes", False)

            def in_spawn(obj_t: float, rt_val: float, ext: bool) -> bool:
                desp = cur_t + BEHIND_CAMERA_TIME if ext else cur_t
                spw = cur_t + rt_val + MOVE_TIME
                return obj_t <= spw and obj_t > desp

            # Notes
            if engine.notes:
                max_rt = engine.reaction_time + MOVE_TIME + 1.0
                start_i = max(0, bisect_left(engine.note_times, cur_t - 1.5) - 5)
                for i in range(start_i, len(engine.notes)):
                    n = engine.notes[i]
                    if n.time > cur_t + max_rt + 5.0 and n.custom_rt is None:
                        break
                    rt = n.custom_rt if n.custom_rt is not None else engine.reaction_time
                    if not in_spawn(n.time, rt, False):
                        continue
                    njs = engine.get_adjusted_njs(n.custom_njs, rt) if n.custom_njs is not None else engine.effective_njs
                    hjd = rt * njs
                    z_dist = engine.get_z_position(n.time, njs, rt, hjd)
                    wx = n.x
                    wy = n.y + engine.player_height_offset
                    if do_move:
                        wy = engine.get_object_y(n.start_y, wy, z_dist, hjd, n.time, rt)
                    jump_prog = (cur_t + rt - n.time) / max(0.001, rt)
                    if do_flip and n.flip_y_height != 0.0:
                        if jump_prog <= 0.0:
                            wx = n.flip_start_x
                        elif jump_prog < 0.5:
                            tf = 2.0 * jump_prog
                            ef = 2.0 * tf * tf if tf < 0.5 else 1.0 - ((-2.0 * tf + 2.0) ** 2) / 2.0
                            wx = n.flip_start_x + (n.x - n.flip_start_x) * ef
                            wy += n.flip_y_height * (0.5 - math.cos(jump_prog * math.pi * 4.0) * 0.5)
                    ang = n.angle
                    if do_rot:
                        if jump_prog <= 0.0:
                            ang = 0.0
                        elif jump_prog < ROTATION_ANIMATION_TIME:
                            ang *= sine_out(jump_prog / ROTATION_ANIMATION_TIME)
                    wy_w = wy + NOTE_PARENT_Y
                    rad = math.radians(ang)
                    ca, sa = math.cos(rad), math.sin(rad)
                    rot_mat = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

                    col = n.custom_color if (use_chroma and n.custom_color is not None) else (
                        engine.colors.left_note if n.color == 0 else engine.colors.right_note
                    )
                    neon = _neon_saber_color(col)
                    rich = col.lerp(neon, 0.45)
                    cube_h = 0.23 if n.is_chain_head else 0.48
                    sc = (0.48 * note_size, cube_h * note_size, 0.48 * note_size)
                    pos_t = (wx, wy_w, z_dist)
                    if simple_notes:
                        simple_cubes.append(_instance_row_tuple(pos_t, sc, rot_mat, (col.r, col.g, col.b, 1.0), 0.0))
                    else:
                        cubes.append(_instance_row_tuple(pos_t, sc, rot_mat, (rich.r, rich.g, rich.b, 1.0), 0.0))

                    # Emissive HDR arrow/dot (triggers bloom!)
                    chev_col = (1.0, 1.0, 1.0, 1.0)
                    halo_col = (neon.r, neon.g, neon.b, 1.0)
                    em_core = 2.0 if not simple_notes else 1.15
                    if not n.is_dot:
                        target_list = chain_chevs if n.is_chain_head else chevrons
                        halo_list = chain_chev_halos if n.is_chain_head else chev_halos
                        if not simple_notes:
                            halo_list.append(_instance_row_tuple(pos_t, (sc[0] * 1.14, sc[1] * 1.14, sc[2]), rot_mat, halo_col, 1.55))
                        target_list.append(_instance_row_tuple(pos_t, sc, rot_mat, chev_col, em_core))
                    else:
                        if not simple_notes:
                            dot_halos.append(_instance_row_tuple(pos_t, (sc[0] * 1.16, sc[1] * 1.16, sc[2]), rot_mat, halo_col, 1.55))
                        dots.append(_instance_row_tuple(pos_t, sc, rot_mat, chev_col, em_core))

            # Chain links
            if engine.chain_links:
                max_rt = engine.reaction_time + MOVE_TIME + 1.0
                start_i = max(0, bisect_left(engine.chain_link_times, cur_t - 1.5) - 5)
                for i in range(start_i, len(engine.chain_links)):
                    cl = engine.chain_links[i]
                    if cl.time > cur_t + max_rt + 5.0 and cl.custom_rt is None:
                        break
                    rt = cl.custom_rt if cl.custom_rt is not None else engine.reaction_time
                    if not in_spawn(cl.time, rt, False):
                        continue
                    njs = engine.get_adjusted_njs(cl.custom_njs, rt) if cl.custom_njs is not None else engine.effective_njs
                    hjd = rt * njs
                    z_dist = engine.get_z_position(cl.time, njs, rt, hjd)
                    wy = cl.y + engine.player_height_offset
                    if do_move:
                        wy = engine.get_object_y(cl.start_y, wy, z_dist, hjd, cl.time, rt)
                    ang = cl.angle
                    if do_rot:
                        jump_t = cur_t + rt
                        rl = rt * ROTATION_ANIMATION_TIME
                        if cl.time > jump_t:
                            ang = 0.0
                        elif cl.time > jump_t - rl and rl > 1e-4:
                            ang *= sine_out((rt - (cl.time - cur_t)) / rl)
                    rad = math.radians(ang)
                    ca, sa = math.cos(rad), math.sin(rad)
                    rot_mat = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
                    col = cl.custom_color if (use_chroma and cl.custom_color is not None) else (
                        engine.colors.left_note if cl.color == 0 else engine.colors.right_note
                    )
                    neon = _neon_saber_color(col)
                    rich = col.lerp(neon, 0.45)
                    sc = (0.44 * note_size, 0.14 * note_size, 0.44 * note_size)
                    pos_t = (cl.x, wy + NOTE_PARENT_Y, z_dist)
                    cubes.append(_instance_row_tuple(pos_t, sc, rot_mat, (rich.r, rich.g, rich.b, 1.0), 0.0))
                    slit_halos.append(_instance_row_tuple(pos_t, (sc[0] * 1.12, sc[1] * 1.14, sc[2]), rot_mat, (neon.r, neon.g, neon.b, 1.0), 1.5))
                    slits.append(_instance_row_tuple(pos_t, sc, rot_mat, (1.0, 1.0, 1.0, 1.0), 1.9))

            # Bombs
            if engine.bombs:
                max_rt = engine.reaction_time + MOVE_TIME + 1.0
                start_i = max(0, bisect_left(engine.bomb_times, cur_t - 1.5) - 5)
                for i in range(start_i, len(engine.bombs)):
                    b = engine.bombs[i]
                    if b.time > cur_t + max_rt + 5.0 and b.custom_rt is None:
                        break
                    rt = b.custom_rt if b.custom_rt is not None else engine.reaction_time
                    if not in_spawn(b.time, rt, True):
                        continue
                    njs = engine.get_adjusted_njs(b.custom_njs, rt) if b.custom_njs is not None else engine.effective_njs
                    hjd = rt * njs
                    z_dist = engine.get_z_position(b.time, njs, rt, hjd)
                    wy = b.y + engine.player_height_offset
                    if do_move:
                        wy = engine.get_object_y(b.start_y, wy, z_dist, hjd, b.time, rt)
                    col = b.custom_color if (use_chroma and b.custom_color is not None) else Color(0.20, 0.22, 0.27, 1.0)
                    bombs.append(_instance_row_tuple((b.x, wy + NOTE_PARENT_Y, z_dist), (1.0, 1.0, 1.0), None, (col.r, col.g, col.b, 1.0), 0.0))

            # Arcs (HDR glowing additive volumetric ribbons)
            if engine.arcs:
                arc_bright = max(0.0, min(2.0, self.settings.get_float("arcbrightness", 1.0)))
                if arc_bright > 0.01:
                    fade_anim = self.settings.get_bool("arcfadeanimation", True)
                    arc_w = max(0.1, min(1.0, self.settings.get_float("arcwidth", 0.5))) * 0.12
                    for a in engine.arcs:
                        rt = a.custom_rt if a.custom_rt is not None else engine.reaction_time
                        if not (a.time <= cur_t <= a.tail_time or (a.time <= cur_t + rt and a.time > cur_t)):
                            continue
                        if not a.base_curve:
                            continue
                        njs = engine.get_adjusted_njs(a.custom_njs, rt) if a.custom_njs is not None else engine.effective_njs
                        hjd = rt * njs
                        z_dist = engine.get_z_position(a.time, njs, rt, hjd)
                        alpha = arc_bright
                        if fade_anim:
                            if not a.has_head_attachment:
                                alpha *= clamp01((engine.current_beat - a.beat) / max(0.001, (a.tail_beat - a.beat) * 0.25))
                            else:
                                alpha *= 1.0 - clamp01(z_dist / max(0.01, engine.half_jump_distance * 0.8))
                        alpha = max(0.05, min(1.0, alpha * 0.92))
                        col = a.custom_color if (use_chroma and a.custom_color is not None) else (
                            engine.colors.left_note if a.color == 0 else engine.colors.right_note
                        )
                        neon = _neon_saber_color(col)
                        njs_mult = njs / max(0.01, engine.base_njs)
                        pts = np.array(a.base_curve, dtype=np.float32)
                        if do_move and len(pts) > 0:
                            arc_len = max(0.001, float(pts[-1, 2]))
                            jd = max(0.01, engine.half_jump_distance)
                            h_sy = a.head_start_y - engine.player_height_offset
                            t_sy = a.tail_start_y - engine.player_height_offset
                            tail_z = z_dist + (a.tail_time - a.time) * njs
                            h_off = engine.get_object_y(h_sy, a.y, z_dist, hjd, a.time, rt) - a.y
                            t_off = engine.get_object_y(t_sy, a.tail_y, tail_z, hjd, a.tail_time, rt) - a.tail_y
                            pz = pts[:, 2]
                            ht = 1.0 - np.array([quad_out(clamp01(float(v / jd))) for v in pz], dtype=np.float32)
                            tt = 1.0 - np.array([quad_out(clamp01(float((arc_len - v) / jd))) for v in pz], dtype=np.float32)
                            rel = np.clip(pz / arc_len, 0.0, 1.0)
                            pts[:, 1] += (h_off * ht) * (1.0 - rel) + (t_off * tt) * rel
                        pts[:, 2] *= njs_mult
                        pts[:, 1] += engine.player_height_offset + NOTE_PARENT_Y
                        pts[:, 2] += z_dist
                        a_rgba = (neon.r * 1.4, neon.g * 1.4, neon.b * 1.4, alpha)
                        for k in range(len(pts) - 1):
                            add_ribbons.extend(_beam_quad_verts(pts[k], pts[k + 1], cam_pos_np, arc_w, a_rgba))

            # Walls (sorted back-to-front for clean translucent blending)
            if engine.walls:
                wall_alpha = max(0.0, min(1.0, self.settings.get_float("wallopacity", 0.5)))
                if wall_alpha > 0.01:
                    w_sort: list[tuple[float, tuple]] = []
                    for w in engine.walls:
                        rt = w.custom_rt if w.custom_rt is not None else engine.reaction_time
                        end_t = w.end_time - BEHIND_CAMERA_TIME
                        if not ((w.time <= cur_t <= end_t) or (w.time <= cur_t + rt + MOVE_TIME and w.time > cur_t + BEHIND_CAMERA_TIME)):
                            continue
                        njs = engine.get_adjusted_njs(w.custom_njs, rt) if w.custom_njs is not None else engine.effective_njs
                        hjd = rt * njs
                        w_len = max(0.06, w.duration_time * (w.custom_njs if w.custom_njs is not None else engine.effective_njs))
                        front_z = engine.get_z_position(w.time, njs, rt, hjd) - 0.25
                        cz_w = front_z + w_len * 0.5
                        wy = w.y + engine.player_height_offset + WALL_PARENT_Y
                        wh = w.height
                        if w.clamp_player_height:
                            bot = wy - wh * 0.5
                            if bot < WALL_PARENT_Y:
                                wy -= (bot - WALL_PARENT_Y)
                            top = wy + wh * 0.5
                            if top > 3.0 + WALL_PARENT_Y:
                                dh = top - (3.0 + WALL_PARENT_Y)
                                wh -= dh
                                wy -= dh * 0.5
                        col = w.custom_color if (use_chroma and w.custom_color is not None) else engine.colors.wall
                        dist_sq = (w.x - cam_pos_np[0]) ** 2 + (wy - cam_pos_np[1]) ** 2 + (cz_w - cam_pos_np[2]) ** 2
                        w_sort.append((dist_sq, _instance_row_tuple((w.x, wy, cz_w), (w.width, wh, w_len), None, (col.r, col.g, col.b, wall_alpha * 0.42), 0.72)))
                    if w_sort:
                        w_sort.sort(key=lambda it: it[0], reverse=True)
                        wall_boxes = [it[1] for it in w_sort]

        # --- Pass 1: HDR Scene Render ---
        self._hdr_fbo.use()
        self.ctx.viewport = (0, 0, gw, gh)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)

        # 1a. Volumetric Sky & Stage Horizon
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.depth_mask = False
        self._sky_prog["u_back_col"].value = back_c
        self._sky_prog["u_center_col"].value = cen_c
        self._sky_prog["u_ring_col"].value = ring_c
        self._sky_prog["u_ambient"].value = float(ambient)
        self._sky_prog["u_glow"].value = float(glow_b)
        self._sky_prog["u_pitch_rad"].value = math.radians(camera.pitch)
        self._sky_prog["u_tan_half_fov"].value = math.tan(math.radians(camera.fov) * 0.5)
        self._sky_prog["u_aspect"].value = aspect
        self._sky_vao.render(moderngl.TRIANGLES)

        self._mesh_prog["u_vp"].write(vp.T.tobytes())
        self._mesh_prog["u_cam_pos"].value = tuple(float(v) for v in camera.pos)
        self._mesh_prog["u_fog_col"].value = fog_rgb
        self._mesh_prog["u_fog_density"].value = 0.011
        self._ribbon_prog["u_vp"].write(vp.T.tobytes())

        # 1b. Planar Floor Reflection Pass (renders inverted world dimly before translucent runway!)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.depth_func = "<"
        if is_mirror_env and float(camera.pos[1]) > 0.02:
            self.ctx.depth_mask = True
            self.ctx.disable(moderngl.BLEND)
            self._mesh_prog["u_clip_y_sign"].value = -1.0
            self._mesh_prog["u_is_reflection"].value = 1.0
            self._draw_instanced(self._box_vao, ring_boxes)
            self._draw_instanced(self._box_vao, ring_glow)
            self._draw_instanced(self._chamfer_vao, cubes)
            self._draw_instanced(self._box_vao, simple_cubes)
            self._draw_instanced(self._chev_vao, chevrons)
            # Clear ONLY depth buffer via fullscreen quad (ctx.clear resets color_mask in moderngl)
            self.ctx.color_mask = (False, False, False, False)
            self.ctx.depth_func = "1"
            self.ctx.depth_mask = True
            self._sky_vao.render(moderngl.TRIANGLES)
            self.ctx.color_mask = (True, True, True, True)
            self.ctx.depth_func = "<"

        # Translucent glossy dark runway & stage deck at y = 0
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.ctx.depth_mask = True
        self._mesh_prog["u_clip_y_sign"].value = 0.0
        self._mesh_prog["u_is_reflection"].value = 0.0
        runway_alpha = 0.54 if is_mirror_env else 0.90
        deck_rows = [
            _instance_row_tuple((0.0, -0.025, 22.0), (2.52, 0.04, 52.0), None, (0.045, 0.06, 0.10, runway_alpha), 0.0),
        ]
        self._draw_instanced(self._box_vao, deck_rows)

        # 1c. Main Opaque 3D Geometry (stage architecture, rings, cubes, chevrons, dots, bombs)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.depth_mask = True
        self._draw_instanced(self._box_vao, stage_boxes)
        self._draw_instanced(self._box_vao, ring_boxes)
        self._draw_instanced(self._box_vao, stage_glow)
        self._draw_instanced(self._box_vao, ring_glow)
        self._draw_instanced(self._chamfer_vao, cubes)
        self._draw_instanced(self._box_vao, simple_cubes)
        self._draw_instanced(self._chev_halo_vao, chev_halos)
        self._draw_instanced(self._chev_vao, chevrons)
        self._draw_instanced(self._chain_chev_halo_vao, chain_chev_halos)
        self._draw_instanced(self._chain_chev_vao, chain_chevs)
        self._draw_instanced(self._dot_halo_vao, dot_halos)
        self._draw_instanced(self._dot_vao, dots)
        self._draw_instanced(self._slit_halo_vao, slit_halos)
        self._draw_instanced(self._slit_vao, slits)
        self._draw_instanced(self._octa_vao, bombs)

        # 1d. Additive Glowing Lasers & Arcs (depth-tested, no depth write)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.depth_mask = False
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
        self._draw_ribbons(add_ribbons)

        # 1e. Alpha-Blended Translucent Beat Saber Walls
        if wall_boxes:
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            self._draw_instanced(self._box_vao, wall_boxes)

        self.ctx.depth_mask = True
        self.ctx.disable(moderngl.BLEND)
        self.ctx.disable(moderngl.DEPTH_TEST)

        # --- Pass 2: Bright-Pass + 2-Pass Separable Gaussian Bloom ---
        bw, bh = self._bloom_fbo[0].size
        self.ctx.viewport = (0, 0, bw, bh)
        self._bloom_fbo[0].use()
        self._hdr_tex.use(location=0)
        self._bright_prog["u_tex"].value = 0
        self._bright_prog["u_threshold"].value = 0.82
        self._bright_vao.render(moderngl.TRIANGLES)

        # Horizontal & Vertical Gaussian blur (2 iterations for rich soft Beat Saber halo)
        for _ in range(2):
            self._bloom_fbo[1].use()
            self._bloom_tex[0].use(location=0)
            self._blur_prog["u_tex"].value = 0
            self._blur_prog["u_dir"].value = (1.6 / float(bw), 0.0)
            self._blur_vao.render(moderngl.TRIANGLES)

            self._bloom_fbo[0].use()
            self._bloom_tex[1].use(location=0)
            self._blur_prog["u_tex"].value = 0
            self._blur_prog["u_dir"].value = (0.0, 1.6 / float(bh))
            self._blur_vao.render(moderngl.TRIANGLES)

        # --- Pass 3: Filmic Tone Mapping + Bloom Composite -> Out FBO (top-down flipped) ---
        self._out_fbo.use()
        self.ctx.viewport = (0, 0, gw, gh)
        self._hdr_tex.use(location=0)
        self._bloom_tex[0].use(location=1)
        self._comp_prog["u_scene"].value = 0
        self._comp_prog["u_bloom"].value = 1
        self._comp_prog["u_bloom_intensity"].value = 0.65 * (0.45 + 0.55 * min(1.5, glow_b))
        self._comp_vao.render(moderngl.TRIANGLES)

        raw = self._out_fbo.read(components=3)
        img = Image.frombytes("RGB", (gw, gh), raw)
        if gw != rw or gh != rh:
            img = img.resize((rw, rh), Image.Resampling.BILINEAR)
        return img
