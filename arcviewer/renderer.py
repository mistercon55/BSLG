"""Fast 3D software renderer (NumPy + Pillow) for Beat Saber maps."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
import math
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from .colors import Color, WHITE
from .easings import clamp01, quad_out, sine_out
from .engine import (
    BEHIND_CAMERA_TIME,
    MOVE_TIME,
    MapEngine,
    ROTATION_ANIMATION_TIME,
    SimArc,
    SimBomb,
    SimChainLink,
    SimNote,
    SimWall,
)
from .settings import SettingsManager

NOTE_PARENT_Y = 0.85
WALL_PARENT_Y = 0.10
NEAR_Z = 0.15

# Unit cube vertices (-0.5..0.5) for simple/wall boxes
_CUBE_VERTS = np.array(
    [
        [-0.5, -0.5, -0.5],  # 0: L B F
        [0.5, -0.5, -0.5],   # 1: R B F
        [0.5, 0.5, -0.5],    # 2: R T F
        [-0.5, 0.5, -0.5],   # 3: L T F
        [-0.5, -0.5, 0.5],   # 4: L B K
        [0.5, -0.5, 0.5],    # 5: R B K
        [0.5, 0.5, 0.5],     # 6: R T K
        [-0.5, 0.5, 0.5],    # 7: L T K
    ],
    dtype=np.float32,
)

# Faces (indices into _CUBE_VERTS) with outward normals in local space
_CUBE_FACES = [
    ((0, 1, 2, 3), (0.0, 0.0, -1.0), 1.00),   # Front (-Z facing player)
    ((5, 4, 7, 6), (0.0, 0.0, 1.0), 0.72),    # Back (+Z)
    ((4, 0, 3, 7), (-1.0, 0.0, 0.0), 0.82),   # Left
    ((1, 5, 6, 2), (1.0, 0.0, 0.0), 0.82),    # Right
    ((3, 2, 6, 7), (0.0, 1.0, 0.0), 1.12),    # Top
    ((4, 5, 1, 0), (0.0, -1.0, 0.0), 0.62),   # Bottom
]


def _order_face_ccw(verts: np.ndarray, idxs: list[int], norm_out: np.ndarray) -> tuple[int, ...]:
    """Order polygon vertex indices counter-clockwise when viewed from norm_out."""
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


def _build_chamfered_cube_mesh(h: float = 0.39) -> tuple[np.ndarray, list[tuple[tuple[int, ...], tuple[float, float, float], str]]]:
    """Build 24-vertex Beat Saber chamfered cube mesh with ordered convex faces."""
    pts: list[list[float]] = []
    # 3 vertices per corner sign (sx, sy, sz)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                pts.append([sx * h, sy * h, sz * 0.5])  # idx base + 0 (z face)
                pts.append([sx * h, sy * 0.5, sz * h])  # idx base + 1 (y face)
                pts.append([sx * 0.5, sy * h, sz * h])  # idx base + 2 (x face)
    verts = np.array(pts, dtype=np.float32)
    faces: list[tuple[tuple[int, ...], tuple[float, float, float], str]] = []

    def c_idx(sx: float, sy: float, sz: float, comp: int) -> int:
        b = ((1 if sx > 0 else 0) * 4 + (1 if sy > 0 else 0) * 2 + (1 if sz > 0 else 0)) * 3
        return b + comp

    # 6 Main square faces
    for s in (-1.0, 1.0):
        # Z faces
        raw = [c_idx(sx, sy, s, 0) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
        nrm = np.array([0.0, 0.0, s], dtype=np.float32)
        faces.append((_order_face_ccw(verts, raw, nrm), (0.0, 0.0, float(s)), "front" if s < 0 else "main"))
        # Y faces
        raw = [c_idx(sx, s, sz, 1) for sx in (-1.0, 1.0) for sz in (-1.0, 1.0)]
        nrm = np.array([0.0, s, 0.0], dtype=np.float32)
        faces.append((_order_face_ccw(verts, raw, nrm), (0.0, float(s), 0.0), "main"))
        # X faces
        raw = [c_idx(s, sy, sz, 2) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
        nrm = np.array([s, 0.0, 0.0], dtype=np.float32)
        faces.append((_order_face_ccw(verts, raw, nrm), (float(s), 0.0, 0.0), "main"))

    # 12 Edge bevel quads
    inv_rt2 = 1.0 / math.sqrt(2.0)
    # Edges along X (bridging Y and Z)
    for sy in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            raw = [c_idx(-1.0, sy, sz, 0), c_idx(1.0, sy, sz, 0), c_idx(-1.0, sy, sz, 1), c_idx(1.0, sy, sz, 1)]
            nrm = np.array([0.0, sy * inv_rt2, sz * inv_rt2], dtype=np.float32)
            faces.append((_order_face_ccw(verts, raw, nrm), (float(nrm[0]), float(nrm[1]), float(nrm[2])), "bevel"))
    # Edges along Y (bridging X and Z)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            raw = [c_idx(sx, -1.0, sz, 0), c_idx(sx, 1.0, sz, 0), c_idx(sx, -1.0, sz, 2), c_idx(sx, 1.0, sz, 2)]
            nrm = np.array([sx * inv_rt2, 0.0, sz * inv_rt2], dtype=np.float32)
            faces.append((_order_face_ccw(verts, raw, nrm), (float(nrm[0]), float(nrm[1]), float(nrm[2])), "bevel"))
    # Edges along Z (bridging X and Y)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            raw = [c_idx(sx, sy, -1.0, 1), c_idx(sx, sy, 1.0, 1), c_idx(sx, sy, -1.0, 2), c_idx(sx, sy, 1.0, 2)]
            nrm = np.array([sx * inv_rt2, sy * inv_rt2, 0.0], dtype=np.float32)
            faces.append((_order_face_ccw(verts, raw, nrm), (float(nrm[0]), float(nrm[1]), float(nrm[2])), "bevel"))

    # 8 Corner triangle caps
    inv_rt3 = 1.0 / math.sqrt(3.0)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                raw = [c_idx(sx, sy, sz, 0), c_idx(sx, sy, sz, 1), c_idx(sx, sy, sz, 2)]
                nrm = np.array([sx * inv_rt3, sy * inv_rt3, sz * inv_rt3], dtype=np.float32)
                faces.append((_order_face_ccw(verts, raw, nrm), (float(nrm[0]), float(nrm[1]), float(nrm[2])), "corner"))

    return verts, faces


_CHAMFER_VERTS, _CHAMFER_FACES = _build_chamfered_cube_mesh(h=0.36)
_CHAMFER_NORMALS_ARR = np.array([f[1] for f in _CHAMFER_FACES], dtype=np.float32)
_CHAMFER_CENTERS_LOCAL = np.array([_CHAMFER_VERTS[list(f[0])].mean(axis=0) for f in _CHAMFER_FACES], dtype=np.float32)
_CHAMFER_FACE_META = tuple(
    (idx, 0 if kind == "front" else (1 if kind == "main" else (2 if kind == "bevel" else 3)))
    for idx, _, kind in _CHAMFER_FACES
)
_FRONT_INSET_LOCAL = np.array(
    [[-0.31, -0.31, -0.501], [0.31, -0.31, -0.501], [0.31, 0.31, -0.501], [-0.31, 0.31, -0.501]],
    dtype=np.float32,
)
_LIGHT_DIR = np.array([0.05, 0.85, -0.52], dtype=np.float32)
_LIGHT_DIR /= float(np.linalg.norm(_LIGHT_DIR))

# Octahedron vertices for bombs
_OCTA_VERTS = np.array(
    [
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
) * 0.22

_OCTA_FACES = [
    ((0, 4, 3), (0.577, 0.577, -0.577)),
    ((0, 2, 4), (-0.577, 0.577, -0.577)),
    ((0, 3, 5), (0.577, 0.577, 0.577)),
    ((0, 5, 2), (-0.577, 0.577, 0.577)),
    ((1, 3, 4), (0.577, -0.577, -0.577)),
    ((1, 4, 2), (-0.577, -0.577, -0.577)),
    ((1, 5, 3), (0.577, -0.577, 0.577)),
    ((1, 2, 5), (-0.577, -0.577, 0.577)),
]

# Arrow & Dot polygons on front face (z = -0.506)
# Note angle=0 in ArcViewer points DOWN (Direction 1 = Down -> 0 deg), angle=180 points UP!
# Let's match ArcViewer Note angle: 0 deg = down, +90 = right?
# Wait: DirectionAngles: 0(Up)=180, 1(Down)=0, 2(Left)=-90, 3(Right)=90.
# With Quaternion.AngleAxis(angle, Vector3.forward): in Unity left-handed (+Z forward),
# +angle around +Z rotates +Y counter-clockwise (towards -X), wait:
# DirectionVector(angle) = (sin(angle), -cos(angle)):
# At angle=0 -> (0, -1) = DOWN.
# At angle=180 -> (0, +1) = UP.
# At angle=-90 -> (-1, 0) = LEFT.
# At angle=+90 -> (+1, 0) = RIGHT.
# So arrow base shape at angle=0 should point DOWN (0, -1)!
# Sleek Beat Saber in-game chevron (at angle=0 -> Down (0, -1)) & dot indicator on front face
_ARROW_LOCAL = np.array(
    [
        [-0.24, 0.24, -0.504],
        [0.00, 0.20, -0.504],
        [0.24, 0.24, -0.504],
        [0.00, 0.05, -0.504],
    ],
    dtype=np.float32,
)

_DOT_LOCAL = np.array(
    [
        [
            0.125 * math.cos(i * math.pi / 6.0),
            0.125 * math.sin(i * math.pi / 6.0),
            -0.504,
        ]
        for i in range(12)
    ],
    dtype=np.float32,
)

_CHAIN_SLIT_LOCAL = np.array(
    [
        [-0.20, 0.06, -0.504],
        [0.20, 0.06, -0.504],
        [0.20, -0.06, -0.504],
        [-0.20, -0.06, -0.504],
    ],
    dtype=np.float32,
)


def _neon_saber_color(col: Color) -> Color:
    """Boost note saber color to bright saturated Beat Saber neon emission without tinting dark/black colors."""
    raw_mx = max(col.r, col.g, col.b, 0.0)
    if raw_mx < 0.12:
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


def _expand_poly_xy(poly: np.ndarray, factor: float, z_offset: float) -> np.ndarray:
    """Scale local front-face glyph around its XY centroid for soft neon bloom layers."""
    out = poly.copy()
    cx = float(out[:, 0].mean())
    cy = float(out[:, 1].mean())
    out[:, 0] = cx + (out[:, 0] - cx) * factor
    out[:, 1] = cy + (out[:, 1] - cy) * factor
    out[:, 2] += z_offset
    return out


_BLOOM_FACTORS = (1.52, 1.25, 1.09, 1.00)
_ARROW_BLOOM = tuple(_expand_poly_xy(_ARROW_LOCAL, f, 0.0) if f != 1.0 else _ARROW_LOCAL for f in _BLOOM_FACTORS)
_ARROW_CHAIN_BASE = _ARROW_LOCAL.copy()
_ARROW_CHAIN_BASE[:, 1] = (_ARROW_CHAIN_BASE[:, 1] - 0.14) * 0.72
_ARROW_CHAIN_BLOOM = tuple(_expand_poly_xy(_ARROW_CHAIN_BASE, f, 0.0) if f != 1.0 else _ARROW_CHAIN_BASE for f in _BLOOM_FACTORS)
_DOT_BLOOM = tuple(_expand_poly_xy(_DOT_LOCAL, f, 0.0) if f != 1.0 else _DOT_LOCAL for f in _BLOOM_FACTORS)
_CHAIN_SLIT_BLOOM = tuple(_expand_poly_xy(_CHAIN_SLIT_LOCAL, f, 0.0) if f != 1.0 else _CHAIN_SLIT_LOCAL for f in _BLOOM_FACTORS)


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


def _euler_to_rot_matrix(pitch_deg: float, yaw_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Camera/world rotation matrix (pitch X, yaw Y, roll Z) in Beat Saber space (+X right, +Y up, +Z fwd)."""
    px, py, pz = math.radians(pitch_deg), math.radians(yaw_deg), math.radians(roll_deg)
    cx, sx = math.cos(px), math.sin(px)
    cy, sy = math.cos(py), math.sin(py)
    cz, sz = math.cos(pz), math.sin(pz)

    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return ry @ rx @ rz


def _clip_poly_near_z(pts: np.ndarray, near_z: float = NEAR_Z) -> Optional[np.ndarray]:
    """Sutherland-Hodgman clip of 3D polygon in camera space against z >= near_z."""
    n = len(pts)
    if n == 0:
        return None
    zs = pts[:, 2]
    if np.all(zs >= near_z):
        return pts
    if np.all(zs < near_z):
        return None
    out = []
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        a_in = a[2] >= near_z
        b_in = b[2] >= near_z
        if a_in and b_in:
            out.append(b)
        elif a_in and not b_in:
            t = (near_z - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
        elif not a_in and b_in:
            t = (near_z - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
            out.append(b)
    if len(out) < 3:
        return None
    return np.asarray(out, dtype=np.float32)


def _clip_seg_near_z(a: np.ndarray, b: np.ndarray, near_z: float = NEAR_Z) -> Optional[tuple[np.ndarray, np.ndarray]]:
    az, bz = float(a[2]), float(b[2])
    if az < near_z and bz < near_z:
        return None
    if az >= near_z and bz >= near_z:
        return a, b
    t = (near_z - az) / (bz - az)
    mid = a + t * (b - a)
    if az < near_z:
        return mid, b
    return a, mid


@dataclass
class CameraState:
    freecam: bool = False
    pos: list[float] = field(default_factory=lambda: [0.0, 1.7, -2.0])
    yaw: float = 0.0
    pitch: float = 0.0
    fov: float = 80.0


class SceneRenderer:
    """Renders Beat Saber 3D environment, objects, and lights into a PIL Image."""

    def __init__(self, settings: SettingsManager):
        self.settings = settings
        self.camera = CameraState()
        self._left_laser_angle = 0.0
        self._right_laser_angle = 0.0
        self._last_time = 0.0
        self._gl_renderer = None
        try:
            from .gl_renderer import GLSceneRenderer
            self._gl_renderer = GLSceneRenderer(settings)
        except Exception:
            self._gl_renderer = None

    def release(self) -> None:
        if self._gl_renderer is not None:
            self._gl_renderer.release()
            self._gl_renderer = None

    def sync_camera_from_settings(self, engine: MapEngine) -> None:
        if self.camera.freecam:
            self.camera.fov = max(40.0, min(110.0, float(self.settings.get_int("freecamfov", 80))))
            return

        ph = max(1.2, min(2.4, self.settings.get_float("playerheight", 1.8)))
        cy = ph - 0.1
        cz = max(-4.0, min(0.0, self.settings.get_float("cameraposition", -2.0)))
        tilt = max(-30, min(30, self.settings.get_int("cameratilt", 0)))
        self.camera.pos = [0.0, cy, cz]
        self.camera.yaw = 0.0
        self.camera.pitch = float(tilt)
        self.camera.fov = max(40.0, min(110.0, float(self.settings.get_int("camerafov", 80))))

    def render(self, engine: MapEngine, width: int, height: int) -> Image.Image:
        width = max(160, width)
        height = max(120, height)
        if self._gl_renderer is not None:
            self.sync_camera_from_settings(engine)
            try:
                return self._gl_renderer.render(engine, self.camera, width, height)
            except Exception:
                pass
        render_scale = max(0.5, min(1.0, self.settings.get_float("renderscale", 1.0)))
        rw = max(160, int(width * render_scale))
        rh = max(120, int(height * render_scale))

        self.sync_camera_from_settings(engine)
        lights = engine.evaluate_lights()

        dt = engine.current_time - self._last_time
        self._last_time = engine.current_time
        if abs(dt) < 0.25:
            self._left_laser_angle = (self._left_laser_angle + lights.left_laser_speed * dt) % 360.0
            self._right_laser_angle = (self._right_laser_angle - lights.right_laser_speed * dt) % 360.0

        # Sky/background tinted subtly by back/center lights & ambient setting
        ambient = max(0.0, min(1.0, self.settings.get_float("ambientlightbrightness", 0.0)))
        glow_b = max(0.0, min(2.0, self.settings.get_float("lightglowbrightness", 1.0)))
        bg_r = 7 + int(lights.back_lasers.r * lights.back_lasers.a * 18.0 * glow_b + ambient * 22.0)
        bg_g = 9 + int(lights.back_lasers.g * lights.back_lasers.a * 18.0 * glow_b + ambient * 22.0)
        bg_b = 15 + int(lights.back_lasers.b * lights.back_lasers.a * 22.0 * glow_b + ambient * 26.0)
        bg_color = (min(255, bg_r), min(255, bg_g), min(255, bg_b))

        img = Image.new("RGB", (rw, rh), bg_color)
        draw = ImageDraw.Draw(img, "RGBA")

        cam_pos = np.array(self.camera.pos, dtype=np.float32)
        # Camera view matrix: inverse of cam rotation (world -> camera)
        cam_rot_inv = _euler_to_rot_matrix(self.camera.pitch, self.camera.yaw).T
        fov_rad = math.radians(self.camera.fov)
        fy = (rh * 0.5) / math.tan(fov_rad * 0.5)
        fx = fy
        cx = rw * 0.5
        cy = rh * 0.5

        def to_cam(pts_world: np.ndarray) -> np.ndarray:
            return (pts_world - cam_pos) @ cam_rot_inv.T

        def project_cam(pts_cam: np.ndarray) -> list[tuple[float, float]]:
            zs = pts_cam[:, 2]
            xs = cx + (pts_cam[:, 0] / zs) * fx
            ys = cy - (pts_cam[:, 1] / zs) * fy
            return list(zip(xs.tolist(), ys.tolist()))

        def draw_world_poly(pts_world: np.ndarray, fill, outline=None, line_w: int = 1) -> None:
            clipped = _clip_poly_near_z(to_cam(pts_world))
            if clipped is None:
                return
            pts2d = project_cam(clipped)
            if len(pts2d) >= 3:
                draw.polygon(pts2d, fill=fill, outline=outline)

        def draw_world_line(p0: np.ndarray, p1: np.ndarray, color, width_px: int = 2) -> None:
            c0 = to_cam(p0[None, :])[0]
            c1 = to_cam(p1[None, :])[0]
            seg = _clip_seg_near_z(c0, c1)
            if seg is None:
                return
            a, b = seg
            x0, y0 = cx + (a[0] / a[2]) * fx, cy - (a[1] / a[2]) * fy
            x1, y1 = cx + (b[0] / b[2]) * fx, cy - (b[1] / b[2]) * fy
            draw.line([(x0, y0), (x1, y1)], fill=color, width=width_px)

        # 1) Background lightshow (horizon glow, rings, rotating lasers, center lights)
        self._draw_environment(draw, rw, rh, lights, glow_b, engine.cut_plane_pos, draw_world_poly, draw_world_line)

        if engine.difficulty is None:
            if rw != width or rh != height:
                return img.resize((width, height), Image.Resampling.BILINEAR)
            return img

        # 2) Collect all visible 3D drawables with depth key (painter's sort back-to-front)
        # Each item: (depth_sq, kind, payload)
        draw_queue: list[tuple[float, str, object]] = []

        cur_t = engine.current_time
        do_move = self.settings.get_bool("moveanimations", True)
        do_rot = self.settings.get_bool("rotateanimations", True)
        do_flip = self.settings.get_bool("flipanimations", True)
        use_chroma_obj = self.settings.get_bool("chromaobjectcolors", True)
        note_size = max(0.5, min(1.0, self.settings.get_float("notesize", 1.0)))
        simple_notes = self.settings.get_bool("simplenotes", False)

        cam_ctx = (cam_pos, cam_rot_inv, fx, fy, cx, cy)

        # Notes
        self._collect_notes(
            engine, cur_t, cam_pos, draw_queue, do_move, do_rot, do_flip,
            use_chroma_obj, note_size, simple_notes, cam_ctx=cam_ctx,
        )
        # Bombs
        self._collect_bombs(engine, cur_t, cam_pos, draw_queue, do_move, use_chroma_obj)
        # Chain links
        self._collect_chain_links(engine, cur_t, cam_pos, draw_queue, do_move, do_rot, use_chroma_obj, note_size, cam_ctx=cam_ctx)
        # Arcs
        self._collect_arcs(engine, cur_t, cam_pos, draw_queue, do_move, use_chroma_obj)
        # Walls
        self._collect_walls(engine, cur_t, cam_pos, draw_queue, use_chroma_obj)

        # Sort farthest first
        draw_queue.sort(key=lambda item: item[0], reverse=True)

        draw_poly = draw.polygon
        draw_line = draw.line
        for _, kind, payload in draw_queue:
            if kind == "poly2d":
                pts2d, fill, outline = payload
                draw_poly(pts2d, fill=fill, outline=outline)
            elif kind == "poly":
                pts_w, fill, outline = payload
                draw_world_poly(pts_w, fill, outline)
            elif kind == "arc":
                pts_w_list, col_rgba, w_px = payload
                c_pts = to_cam(pts_w_list)
                for k in range(len(c_pts) - 1):
                    seg = _clip_seg_near_z(c_pts[k], c_pts[k + 1])
                    if seg is None:
                        continue
                    a, b = seg
                    x0, y0 = cx + (a[0] / a[2]) * fx, cy - (a[1] / a[2]) * fy
                    x1, y1 = cx + (b[0] / b[2]) * fx, cy - (b[1] / b[2]) * fy
                    dist_avg = max(1.0, (a[2] + b[2]) * 0.5)
                    lw = max(1, int(w_px * (8.0 / dist_avg)))
                    draw_line([(x0, y0), (x1, y1)], fill=col_rgba, width=lw)

        if rw != width or rh != height:
            return img.resize((width, height), Image.Resampling.BILINEAR)
        return img

    def _draw_environment(self, draw, rw, rh, lights, glow_b, cut_plane_z, draw_world_poly, draw_world_line) -> None:
        # Back lasers (fanning beams far away at z=55)
        if lights.back_lasers.a > 0.01:
            bc = lights.back_lasers.to_rgba255(min(1.0, lights.back_lasers.a * 0.45 * glow_b))
            for i in range(-4, 5):
                x0 = i * 1.4
                x1 = i * 3.8
                draw_world_line(
                    np.array([x0, 0.0, 56.0], dtype=np.float32),
                    np.array([x1, 16.0, 60.0], dtype=np.float32),
                    bc,
                    width_px=3,
                )

        # Center lights (vertical pillars / chevron in background)
        if lights.center_lights.a > 0.01:
            cc = lights.center_lights.to_rgba255(min(1.0, lights.center_lights.a * 0.55 * glow_b))
            for sx in (-1.2, 1.2):
                draw_world_line(
                    np.array([sx, 0.0, 52.0], dtype=np.float32),
                    np.array([sx * 0.4, 14.0, 52.0], dtype=np.float32),
                    cc,
                    width_px=4,
                )

        # Left & Right Rotating Lasers
        for side, col, ang in ((-1.0, lights.left_lasers, self._left_laser_angle), (1.0, lights.right_lasers, self._right_laser_angle)):
            if col.a > 0.01:
                rgba = col.to_rgba255(min(1.0, col.a * 0.5 * glow_b))
                for k in range(3):
                    a_rad = math.radians(ang + k * 25.0)
                    bx = side * (6.5 + k * 1.4)
                    by = -1.0
                    bz = 26.0 + k * 7.0
                    tx = bx + math.sin(a_rad) * 18.0 * (-side)
                    ty = by + abs(math.cos(a_rad)) * 22.0 + 4.0
                    draw_world_line(
                        np.array([bx, by, bz], dtype=np.float32),
                        np.array([tx, ty, bz + 2.0], dtype=np.float32),
                        rgba,
                        width_px=3,
                    )

        # Environment rings
        ring_col = lights.rings
        ring_rgba = ring_col.to_rgba255(min(1.0, max(0.06, ring_col.a * 0.45 * glow_b)))
        r_rots = lights.ring_rotations if len(lights.ring_rotations) >= 5 else (lights.ring_rotation,) * 5
        r_zooms = lights.ring_zooms if len(lights.ring_zooms) >= 5 else (lights.ring_zoom,) * 5
        for idx_r, rz in enumerate((16.0, 24.0, 32.0, 40.0, 48.0)):
            ring_rot = math.radians(r_rots[idx_r] + idx_r * 6.0 + 45.0)
            radius = 8.5 - r_zooms[idx_r] * 1.6
            pts = []
            for k in range(4):
                a = ring_rot + k * (math.pi * 0.5)
                pts.append(np.array([math.cos(a) * radius, 1.6 + math.sin(a) * radius, rz], dtype=np.float32))
            for k in range(4):
                draw_world_line(pts[k], pts[(k + 1) % 4], ring_rgba, width_px=2)

        # Track runway
        track_poly = np.array(
            [[-1.25, 0.0, -3.0], [1.25, 0.0, -3.0], [1.25, 0.0, 48.0], [-1.25, 0.0, 48.0]],
            dtype=np.float32,
        )
        draw_world_poly(track_poly, (16, 20, 32, 235), None)

        # Lane divider lines & glowing rails
        rail_col = lights.center_lights if lights.center_lights.a > 0.05 else lights.rings
        rail_rgba = rail_col.to_rgba255(max(0.28, min(1.0, rail_col.a * 0.8))) if rail_col.a > 0.02 else (60, 120, 200, 140)
        for lx in (-1.25, 1.25):
            draw_world_line(
                np.array([lx, 0.01, -3.0], dtype=np.float32),
                np.array([lx, 0.01, 48.0], dtype=np.float32),
                rail_rgba,
                width_px=2,
            )
        for lx in (-0.6, 0.0, 0.6):
            draw_world_line(
                np.array([lx, 0.005, -2.0], dtype=np.float32),
                np.array([lx, 0.005, 42.0], dtype=np.float32),
                (55, 65, 90, 120),
                width_px=1,
            )

        # Cut-plane line
        draw_world_line(
            np.array([-1.25, 0.015, cut_plane_z], dtype=np.float32),
            np.array([1.25, 0.015, cut_plane_z], dtype=np.float32),
            (220, 230, 255, 160),
            width_px=2,
        )

    def _in_spawn_range(self, engine: MapEngine, obj_time: float, rt: float, extend_behind: bool) -> bool:
        despawn_t = engine.current_time + BEHIND_CAMERA_TIME if extend_behind else engine.current_time
        spawn_t = engine.current_time + rt + MOVE_TIME
        return obj_time <= spawn_t and obj_time > despawn_t

    def _emit_box(self, center: np.ndarray, scale: np.ndarray, rot_mat: Optional[np.ndarray], cam_pos: np.ndarray,
                  base_color: Color, alpha: float, outline_rgba, draw_queue: list, force_all_faces: bool = False) -> None:
        verts = _CUBE_VERTS * scale
        if rot_mat is not None:
            verts = verts @ rot_mat.T
        verts = verts + center

        for idx_tuple, norm_local, shade in _CUBE_FACES:
            norm_w = norm_local if rot_mat is None else (rot_mat @ np.array(norm_local, dtype=np.float32))
            face_center = verts[list(idx_tuple)].mean(axis=0)
            view_dir = cam_pos - face_center
            if not force_all_faces and float(np.dot(norm_w, view_dir)) <= 0.0:
                continue
            c_shaded = Color(base_color.r * shade, base_color.g * shade, base_color.b * shade, alpha).clamped()
            depth = float(np.dot(view_dir, view_dir))
            draw_queue.append((depth, "poly", (verts[list(idx_tuple)], c_shaded.to_rgba255(), outline_rgba)))

    def _emit_beatsaber_cube(
        self,
        center: np.ndarray,
        scale: np.ndarray,
        rot_mat: np.ndarray,
        cam_pos: np.ndarray,
        base_color: Color,
        err_outline,
        draw_queue: list,
        simple_notes: bool = False,
        cam_ctx: Optional[tuple] = None,
    ) -> float:
        """Emit Beat Saber glossy chamfered cube using vectorized cam projection."""
        if simple_notes:
            verts = (_CUBE_VERTS * scale) @ rot_mat.T + center
            front_depth = float(np.dot(cam_pos - center, cam_pos - center))
            for idx_tuple, norm_local, shade in _CUBE_FACES:
                norm_w = rot_mat @ np.array(norm_local, dtype=np.float32)
                fc = verts[list(idx_tuple)].mean(axis=0)
                vdir = cam_pos - fc
                if float(np.dot(norm_w, vdir)) <= 0.0:
                    continue
                c_sh = Color(base_color.r * shade, base_color.g * shade, base_color.b * shade, 1.0).clamped()
                d = float(np.dot(vdir, vdir))
                if idx_tuple == (0, 1, 2, 3):
                    front_depth = d
                draw_queue.append((d, "poly", (verts[list(idx_tuple)], c_sh.to_rgba255(), err_outline)))
            return front_depth

        neon = _neon_saber_color(base_color)
        rich = base_color.lerp(neon, 0.45)
        rot_t = rot_mat.T
        verts = (_CHAMFER_VERTS * scale) @ rot_t + center
        norms_w = _CHAMFER_NORMALS_ARR @ rot_t
        fcs = (_CHAMFER_CENTERS_LOCAL * scale) @ rot_t + center
        vdirs = cam_pos - fcs
        facings = np.einsum("ij,ij->i", norms_w, vdirs)
        depths = np.einsum("ij,ij->i", vdirs, vdirs)
        ndotls = np.maximum(0.0, norms_w @ _LIGHT_DIR)

        vs2d = None
        if cam_ctx is not None:
            c_pos, cam_rot_inv, fx, fy, cx, cy = cam_ctx
            verts_cam = (verts - c_pos) @ cam_rot_inv.T
            zs = verts_cam[:, 2]
            if float(zs.min()) >= NEAR_Z:
                inv_z = 1.0 / zs
                x2 = cx + verts_cam[:, 0] * inv_z * fx
                y2 = cy - verts_cam[:, 1] * inv_z * fy
                vs2d = list(zip(x2.tolist(), y2.tolist()))

        front_depth = float(np.dot(cam_pos - center, cam_pos - center))
        front_visible = False

        rim_line = err_outline if err_outline is not None else Color(
            min(1.0, 0.82 * neon.r + 0.14), min(1.0, 0.82 * neon.g + 0.14), min(1.0, 0.82 * neon.b + 0.14), 0.52
        ).clamped().to_rgba255()
        frame_line = err_outline if err_outline is not None else Color(
            0.25 * rich.r, 0.25 * rich.g, 0.28 * rich.b, 0.65
        ).clamped().to_rgba255()

        for fi, (idx_tuple, fkind) in enumerate(_CHAMFER_FACE_META):
            if float(facings[fi]) <= 0.0:
                continue
            ndotl = float(ndotls[fi])
            d = float(depths[fi])

            if fkind == 0:
                front_depth = d
                front_visible = True
                s = 0.40 + 0.10 * ndotl
                fill = Color(rich.r * s, rich.g * s, rich.b * s, 1.0).clamped().to_rgba255()
                out_c = frame_line
            elif fkind == 1:
                s = 0.46 + 0.34 * ndotl
                fill = Color(rich.r * s, rich.g * s, rich.b * s, 1.0).clamped().to_rgba255()
                out_c = err_outline
            else:
                nw = norms_w[fi]
                spec = max(0.0, 0.65 * float(nw[1]) - 0.45 * float(nw[2]) + 0.35)
                s = 0.56 + 0.28 * spec + 0.14 * ndotl
                fill = Color(
                    min(1.0, rich.r * s + 0.04 * spec),
                    min(1.0, rich.g * s + 0.04 * spec),
                    min(1.0, rich.b * s + 0.05 * spec),
                    1.0,
                ).clamped().to_rgba255()
                out_c = rim_line if fkind == 2 else err_outline

            if vs2d is not None:
                draw_queue.append((d, "poly2d", ([vs2d[j] for j in idx_tuple], fill, out_c)))
            else:
                draw_queue.append((d, "poly", (verts[list(idx_tuple)], fill, out_c)))

        if front_visible:
            inset_w = (_FRONT_INSET_LOCAL * scale) @ rot_t + center
            c_inset = Color(
                rich.r * 0.68 + 0.02,
                rich.g * 0.68 + 0.02,
                rich.b * 0.68 + 0.03,
                1.0,
            ).clamped().to_rgba255()
            if cam_ctx is not None:
                c_pos, cam_rot_inv, fx, fy, cx, cy = cam_ctx
                ic = (inset_w - c_pos) @ cam_rot_inv.T
                zs_i = ic[:, 2]
                if float(zs_i.min()) >= NEAR_Z:
                    inv_zi = 1.0 / zs_i
                    pts2d = list(zip((cx + ic[:, 0] * inv_zi * fx).tolist(), (cy - ic[:, 1] * inv_zi * fy).tolist()))
                    draw_queue.append((front_depth - 0.0003, "poly2d", (pts2d, c_inset, frame_line)))
                    return front_depth
            draw_queue.append((front_depth - 0.0003, "poly", (inset_w, c_inset, frame_line)))

        return front_depth

    def _emit_neon_glyph(
        self,
        bloom_polys: tuple[np.ndarray, ...],
        scale: np.ndarray,
        rot_mat: np.ndarray,
        center: np.ndarray,
        base_color: Color,
        front_depth: float,
        draw_queue: list,
        simple_notes: bool = False,
        cam_ctx: Optional[tuple] = None,
    ) -> None:
        """Emit white-hot chevron/dot indicator wrapped in layered colored neon bloom."""
        rot_t = rot_mat.T
        if simple_notes:
            pts_w = (bloom_polys[-1] * scale) @ rot_t + center
            draw_queue.append((front_depth - 0.001, "poly", (pts_w, (245, 248, 255, 255), None)))
            return

        neon = _neon_saber_color(base_color)
        inner_halo = neon.lerp(WHITE, 0.45)

        if front_depth > 484.0:
            # Far LOD: bright halo + core without redundant far sub-pixel rings
            layer_pairs = (
                (bloom_polys[2], front_depth - 0.0008, neon.to_rgba255(0.75)),
                (bloom_polys[3], front_depth - 0.0012, (255, 255, 255, 255)),
            )
        else:
            layer_pairs = (
                (bloom_polys[0], front_depth - 0.0006, neon.to_rgba255(0.26)),
                (bloom_polys[1], front_depth - 0.0008, neon.to_rgba255(0.58)),
                (bloom_polys[2], front_depth - 0.0010, inner_halo.to_rgba255(0.92)),
                (bloom_polys[3], front_depth - 0.0012, (255, 255, 255, 255)),
            )

        for poly, d_layer, rgba in layer_pairs:
            pts_w = (poly * scale) @ rot_t + center
            if cam_ctx is not None:
                c_pos, cam_rot_inv, fx, fy, cx, cy = cam_ctx
                pc = (pts_w - c_pos) @ cam_rot_inv.T
                zs = pc[:, 2]
                if float(zs.min()) >= NEAR_Z:
                    inv_z = 1.0 / zs
                    pts2d = list(zip((cx + pc[:, 0] * inv_z * fx).tolist(), (cy - pc[:, 1] * inv_z * fy).tolist()))
                    draw_queue.append((d_layer, "poly2d", (pts2d, rgba, None)))
                    continue
            draw_queue.append((d_layer, "poly", (pts_w, rgba, None)))

    def _collect_notes(
        self, engine: MapEngine, cur_t: float, cam_pos: np.ndarray, draw_queue: list,
        do_move: bool, do_rot: bool, do_flip: bool,
        use_chroma: bool, note_size: float, simple_notes: bool,
        cam_ctx: Optional[tuple] = None,
    ) -> None:
        if not engine.notes:
            return
        max_rt = engine.reaction_time + MOVE_TIME + 1.0
        start_i = max(0, bisect_left(engine.note_times, cur_t - 1.5) - 5)
        for i in range(start_i, len(engine.notes)):
            n = engine.notes[i]
            if n.time > cur_t + max_rt + 5.0 and n.custom_rt is None:
                break
            rt = n.custom_rt if n.custom_rt is not None else engine.reaction_time
            if not self._in_spawn_range(engine, n.time, rt, False):
                continue

            njs = engine.get_adjusted_njs(n.custom_njs, rt) if n.custom_njs is not None else engine.effective_njs
            hjd = rt * njs
            z_dist = engine.get_z_position(n.time, njs, rt, hjd)

            wx = n.x
            wy = n.y + engine.player_height_offset
            if do_move:
                wy = engine.get_object_y(n.start_y, wy, z_dist, hjd, n.time, rt)

            jump_time = cur_t + rt
            jump_prog = (jump_time - n.time) / max(0.001, rt)
            if do_flip and n.flip_y_height != 0.0:
                if jump_prog <= 0.0:
                    wx = n.flip_start_x
                elif jump_prog < 0.5:
                    t_f = 2.0 * jump_prog
                    ease_f = 2.0 * t_f * t_f if t_f < 0.5 else 1.0 - ((-2.0 * t_f + 2.0) ** 2) / 2.0
                    wx = n.flip_start_x + (n.x - n.flip_start_x) * ease_f
                    wy += n.flip_y_height * (0.5 - math.cos(jump_prog * math.pi * 4.0) * 0.5)

            ang = n.angle
            if do_rot:
                if jump_prog <= 0.0:
                    ang = 0.0
                elif jump_prog < ROTATION_ANIMATION_TIME:
                    ang *= sine_out(jump_prog / ROTATION_ANIMATION_TIME)

            wy_world = wy + NOTE_PARENT_Y
            center = np.array([wx, wy_world, z_dist], dtype=np.float32)

            # Z-axis rotation matrix
            rad = math.radians(ang)
            ca, sa = math.cos(rad), math.sin(rad)
            rot_mat = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

            col = n.custom_color if (use_chroma and n.custom_color is not None) else (
                engine.colors.left_note if n.color == 0 else engine.colors.right_note
            )

            cube_h = 0.23 if n.is_chain_head else 0.48
            scale = np.array([0.48 * note_size, cube_h * note_size, 0.48 * note_size], dtype=np.float32)

            front_depth = self._emit_beatsaber_cube(
                center, scale, rot_mat, cam_pos, col, None, draw_queue, simple_notes=simple_notes, cam_ctx=cam_ctx
            )

            # Glowing neon arrow or dot on front face (only if front face faces camera)
            if float(np.dot(-rot_mat[:, 2], cam_pos - center)) > 0.0:
                if not n.is_dot:
                    bloom = _ARROW_CHAIN_BLOOM if n.is_chain_head else _ARROW_BLOOM
                    self._emit_neon_glyph(
                        bloom, scale, rot_mat, center, col, front_depth, draw_queue, simple_notes=simple_notes, cam_ctx=cam_ctx
                    )
                else:
                    self._emit_neon_glyph(
                        _DOT_BLOOM, scale, rot_mat, center, col, front_depth, draw_queue, simple_notes=simple_notes, cam_ctx=cam_ctx
                    )

    def _collect_bombs(
        self, engine: MapEngine, cur_t: float, cam_pos: np.ndarray, draw_queue: list,
        do_move: bool, use_chroma: bool,
    ) -> None:
        if not engine.bombs:
            return
        max_rt = engine.reaction_time + MOVE_TIME + 1.0
        start_i = max(0, bisect_left(engine.bomb_times, cur_t - 1.5) - 5)
        for i in range(start_i, len(engine.bombs)):
            b = engine.bombs[i]
            if b.time > cur_t + max_rt + 5.0 and b.custom_rt is None:
                break
            rt = b.custom_rt if b.custom_rt is not None else engine.reaction_time
            if not self._in_spawn_range(engine, b.time, rt, True):
                continue
            njs = engine.get_adjusted_njs(b.custom_njs, rt) if b.custom_njs is not None else engine.effective_njs
            hjd = rt * njs
            z_dist = engine.get_z_position(b.time, njs, rt, hjd)
            wy = b.y + engine.player_height_offset
            if do_move:
                wy = engine.get_object_y(b.start_y, wy, z_dist, hjd, b.time, rt)
            center = np.array([b.x, wy + NOTE_PARENT_Y, z_dist], dtype=np.float32)

            col = b.custom_color if (use_chroma and b.custom_color is not None) else Color(0.18, 0.19, 0.22, 1.0)
            outline = (255, 70, 70, 120)
            verts = _OCTA_VERTS + center
            for idx_tuple, norm_local in _OCTA_FACES:
                fc = verts[list(idx_tuple)].mean(axis=0)
                vdir = cam_pos - fc
                if float(np.dot(norm_local, vdir)) <= 0.0:
                    continue
                shade = 0.65 + 0.45 * max(0.0, norm_local[1])
                c_sh = Color(col.r * shade, col.g * shade, col.b * shade, 1.0).clamped()
                draw_queue.append((float(np.dot(vdir, vdir)), "poly", (verts[list(idx_tuple)], c_sh.to_rgba255(), outline)))

    def _collect_chain_links(
        self, engine: MapEngine, cur_t: float, cam_pos: np.ndarray, draw_queue: list,
        do_move: bool, do_rot: bool, use_chroma: bool, note_size: float,
        cam_ctx: Optional[tuple] = None,
    ) -> None:
        if not engine.chain_links:
            return
        max_rt = engine.reaction_time + MOVE_TIME + 1.0
        start_i = max(0, bisect_left(engine.chain_link_times, cur_t - 1.5) - 5)
        for i in range(start_i, len(engine.chain_links)):
            cl = engine.chain_links[i]
            if cl.time > cur_t + max_rt + 5.0 and cl.custom_rt is None:
                break
            rt = cl.custom_rt if cl.custom_rt is not None else engine.reaction_time
            if not self._in_spawn_range(engine, cl.time, rt, False):
                continue
            njs = engine.get_adjusted_njs(cl.custom_njs, rt) if cl.custom_njs is not None else engine.effective_njs
            hjd = rt * njs
            z_dist = engine.get_z_position(cl.time, njs, rt, hjd)
            wy = cl.y + engine.player_height_offset
            if do_move:
                wy = engine.get_object_y(cl.start_y, wy, z_dist, hjd, cl.time, rt)
            ang = cl.angle
            if do_rot:
                jump_time = cur_t + rt
                rot_len = rt * ROTATION_ANIMATION_TIME
                if cl.time > jump_time:
                    ang = 0.0
                elif cl.time > jump_time - rot_len and rot_len > 1e-4:
                    prog = (rt - (cl.time - cur_t)) / rot_len
                    ang *= sine_out(prog)

            center = np.array([cl.x, wy + NOTE_PARENT_Y, z_dist], dtype=np.float32)
            rad = math.radians(ang)
            ca, sa = math.cos(rad), math.sin(rad)
            rot_mat = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

            col = cl.custom_color if (use_chroma and cl.custom_color is not None) else (
                engine.colors.left_note if cl.color == 0 else engine.colors.right_note
            )

            scale = np.array([0.44 * note_size, 0.14 * note_size, 0.44 * note_size], dtype=np.float32)
            front_depth = self._emit_beatsaber_cube(
                center, scale, rot_mat, cam_pos, col, None, draw_queue, simple_notes=False, cam_ctx=cam_ctx
            )
            if float(np.dot(-rot_mat[:, 2], cam_pos - center)) > 0.0:
                self._emit_neon_glyph(_CHAIN_SLIT_BLOOM, scale, rot_mat, center, col, front_depth, draw_queue, simple_notes=False, cam_ctx=cam_ctx)

    def _collect_arcs(
        self, engine: MapEngine, cur_t: float, cam_pos: np.ndarray, draw_queue: list,
        do_move: bool, use_chroma: bool,
    ) -> None:
        if not engine.arcs:
            return
        arc_bright = max(0.0, min(2.0, self.settings.get_float("arcbrightness", 1.0)))
        if arc_bright <= 0.01:
            return
        fade_anim = self.settings.get_bool("arcfadeanimation", True)
        arc_width = max(0.1, min(1.0, self.settings.get_float("arcwidth", 0.5)))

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
                    fade_beats = max(0.001, (a.tail_beat - a.beat) * 0.25)
                    alpha *= clamp01((engine.current_beat - a.beat) / fade_beats)
                else:
                    full_pos = max(0.01, engine.half_jump_distance * 0.8)
                    alpha *= 1.0 - clamp01(z_dist / full_pos)
            alpha = max(0.05, min(1.0, alpha * 0.85))

            col = a.custom_color if (use_chroma and a.custom_color is not None) else (
                engine.colors.left_note if a.color == 0 else engine.colors.right_note
            )
            rgba = col.to_rgba255(alpha)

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

            # Clip curve segments behind cut plane when past
            mid_pt = pts[len(pts) // 2]
            vdir = cam_pos - mid_pt
            depth = float(np.dot(vdir, vdir))
            draw_queue.append((depth, "arc", (pts, rgba, arc_width * 18.0)))

    def _collect_walls(
        self, engine: MapEngine, cur_t: float, cam_pos: np.ndarray, draw_queue: list, use_chroma: bool
    ) -> None:
        if not engine.walls:
            return
        wall_alpha = max(0.0, min(1.0, self.settings.get_float("wallopacity", 0.5)))
        if wall_alpha <= 0.01:
            return

        for w in engine.walls:
            rt = w.custom_rt if w.custom_rt is not None else engine.reaction_time
            end_t = w.end_time - BEHIND_CAMERA_TIME
            in_range = (w.time <= cur_t <= end_t) or (w.time <= cur_t + rt + MOVE_TIME and w.time > cur_t + BEHIND_CAMERA_TIME)
            if not in_range:
                continue

            njs = engine.get_adjusted_njs(w.custom_njs, rt) if w.custom_njs is not None else engine.effective_njs
            hjd = rt * njs
            w_len = max(0.06, w.duration_time * (w.custom_njs if w.custom_njs is not None else engine.effective_njs))
            front_z = engine.get_z_position(w.time, njs, rt, hjd) - 0.25
            center_z = front_z + w_len * 0.5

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
            outline = col.to_rgba255(min(1.0, wall_alpha + 0.35))
            center = np.array([w.x, wy, center_z], dtype=np.float32)
            scale = np.array([w.width, wh, w_len], dtype=np.float32)
            self._emit_box(center, scale, None, cam_pos, col, wall_alpha * 0.55, outline, draw_queue, force_all_faces=True)
