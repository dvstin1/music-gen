#!/usr/bin/env python3
# copyright 2026 Dustin Massop, License: GPLv2
"""Low-poly 3D dusk narrative visualizer & ffmpeg MP4 exporter for Evening Bike Ride."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import wave

import numpy as np

from config import SAMPLE_RATE, format_timestamp, track_map_path, track_master_wav, track_output_dir

# Native low-poly 3D canvas & output resolutions
NATIVE_W: int = 480
NATIVE_H: int = 360
PREVIEW_W: int = 960
PREVIEW_H: int = 720
EXPORT_W: int = 1280
EXPORT_H: int = 960
FPS: int = 30

# Directional warm sunset-horizon light (soft evening twilight, never pitch black)
SUN_DIR: np.ndarray = np.array([-0.55, 0.58, 0.60], dtype=np.float32)
SUN_DIR = SUN_DIR / float(np.linalg.norm(SUN_DIR))


# ---------------------------------------------------------------------------
# Audio Analysis (Bass Stem Cadence Envelope at 30 FPS)
# ---------------------------------------------------------------------------


@dataclass
class RideAudioData:
    """Precomputed 30 FPS bass envelope & section timings from arrangement_map.json."""

    duration_sec: float
    total_frames: int
    bass_env: np.ndarray        # [0..1] smoothed bass amplitude driving pedal RPM & speed
    bass_pulse: np.ndarray      # [0..1] snappier bass hits for subtle energy pulses
    t_road_merge: float         # Bar 13 (0:30)
    t_car_start: float          # Bar 24 (~0:57.5)
    t_car_end: float            # Bar 36 (1:30)
    t_break_start: float        # Bar 49 (2:00)
    t_break_end: float          # Bar 65 (2:40)
    t_outro_start: float        # Bar 85 (3:30)


def load_wav_stereo_mono(wav_path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Load 16-bit WAV into (stereo_int16, mono_float32, sample_rate)."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    data = raw.reshape(-1, ch)
    if ch == 1:
        data = np.repeat(data, 2, axis=1)
    stereo = np.ascontiguousarray(data)
    mono = stereo.mean(axis=1, dtype=np.float32) / 32768.0
    return stereo, mono, sr


def extract_ride_audio_data(
    master_mono: np.ndarray,
    sr: int,
    amap: dict,
    bass_mono: np.ndarray | None = None,
) -> RideAudioData:
    """Compute 30 FPS bass cadence envelope from stem_bass.wav (or low-passed master)."""
    duration_sec = master_mono.shape[0] / float(sr)
    total_frames = max(1, int(round(duration_sec * FPS)))
    hop = max(1, int(round(sr / float(FPS))))

    source = bass_mono if (bass_mono is not None and bass_mono.shape[0] > 0) else master_mono
    use_lowpass = bass_mono is None

    raw_bass = np.zeros(total_frames, dtype=np.float32)
    for f in range(total_frames):
        s0 = f * hop
        s1 = min(source.shape[0], s0 + hop)
        seg = source[s0:s1]
        if seg.size < 16:
            continue
        if use_lowpass:
            spec = np.abs(np.fft.rfft(seg))
            freqs = np.fft.rfftfreq(seg.size, d=1.0 / float(sr))
            mask = freqs < 150.0
            raw_bass[f] = float(np.mean(spec[mask])) if np.any(mask) else 0.0
        else:
            raw_bass[f] = float(np.sqrt(np.mean(seg * seg)))

    p95 = float(np.percentile(raw_bass, 95.0)) if raw_bass.size else 1.0
    norm_bass = np.clip(raw_bass / max(1e-6, p95), 0.0, 1.0).astype(np.float32)

    # Smooth cadence envelope (prevents jittery leg speed) + snappier pulse envelope
    k_smooth = np.ones(12, dtype=np.float32) / 12.0
    k_pulse = np.ones(4, dtype=np.float32) / 4.0
    bass_env = np.convolve(norm_bass, k_smooth, mode="same").astype(np.float32)
    bass_pulse = np.convolve(norm_bass, k_pulse, mode="same").astype(np.float32)

    bars = amap.get("bars", [])

    def _bar_time(bar_1based: int, default_s: float) -> float:
        idx = bar_1based - 1
        if 0 <= idx < len(bars):
            return float(bars[idx]["start_sec"])
        return default_s

    return RideAudioData(
        duration_sec=duration_sec,
        total_frames=total_frames,
        bass_env=bass_env,
        bass_pulse=bass_pulse,
        t_road_merge=_bar_time(13, 30.0),
        t_car_start=_bar_time(24, 57.5),
        t_car_end=_bar_time(37, 90.0),
        t_break_start=_bar_time(49, 120.0),
        t_break_end=_bar_time(65, 160.0),
        t_outro_start=_bar_time(85, 210.0),
    )


# ---------------------------------------------------------------------------
# Narrative Choreography & Physics Simulation (Deterministic 30 FPS)
# ---------------------------------------------------------------------------


@dataclass
class RideTimeline:
    """Pre-integrated 30 FPS bicycle, rider, camera, car, and corner store state."""

    dist_z: np.ndarray          # (F,) world Z distance along path/road
    speed: np.ndarray           # (F,) instantaneous forward speed (u/s)
    bike_x: np.ndarray          # (F,) lateral X position
    bike_yaw: np.ndarray        # (F,) heading yaw in radians
    crank_ang: np.ndarray       # (F,) pedal crank angle in radians
    wheel_ang: np.ndarray       # (F,) wheel spin angle in radians
    foot_down: np.ndarray       # (F,) [0..1] blend planting left foot on ground when parked
    drink_phase: np.ndarray     # (F,) [0..4] 0=hands on bars, 1=reach cage, 2=sip, 3=pause, 4=return
    bottle_in_hand: np.ndarray  # (F,) bool whether water bottle is held by right hand
    cam_orbit: np.ndarray       # (F,) [0..1] camera orbit blend for cozy corner store close-up
    car_z: np.ndarray           # (F,) passing car Z coordinate (NaN when off-stage)
    z_merge_start: float        # world Z where park path begins widening to road
    z_merge_end: float          # world Z where full two-lane road begins
    z_store: float              # exact world Z where corner store stands


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    u = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return u * u * (3.0 - 2.0 * u)


def road_center_x(z: float, z_merge_start: float, z_merge_end: float) -> float:
    """Winding park path S-curve that straightens cleanly into the two-lane evening road."""
    # Park path meanders softly; once on the evening road, curves are broad and gentle
    straight = _smoothstep(z_merge_start, z_merge_end, z)
    park_curve = 2.6 * math.sin(z * 0.048) + 1.1 * math.cos(z * 0.023)
    road_curve = 1.4 * math.sin(z * 0.0085)
    return park_curve * (1.0 - straight) + road_curve * straight


def road_width_at(z: float, z_merge_start: float, z_merge_end: float) -> float:
    """Narrow park path (2.8 u) widening seamlessly into a two-lane evening road (7.8 u)."""
    u = _smoothstep(z_merge_start, z_merge_end, z)
    return 2.8 + (7.8 - 2.8) * u


def simulate_ride(audio: RideAudioData) -> RideTimeline:
    """Integrate bass-driven riding speed, pedaling, passing car, & corner store stop."""
    n = audio.total_frames
    dt = 1.0 / float(FPS)

    dist_z = np.zeros(n, dtype=np.float32)
    speed = np.zeros(n, dtype=np.float32)
    bike_x = np.zeros(n, dtype=np.float32)
    bike_yaw = np.zeros(n, dtype=np.float32)
    crank_ang = np.zeros(n, dtype=np.float32)
    wheel_ang = np.zeros(n, dtype=np.float32)
    foot_down = np.zeros(n, dtype=np.float32)
    drink_phase = np.zeros(n, dtype=np.float32)
    bottle_in_hand = np.zeros(n, dtype=bool)
    cam_orbit = np.zeros(n, dtype=np.float32)
    car_z = np.full(n, np.nan, dtype=np.float32)

    cur_z = 0.0
    cur_spd = 3.2
    cur_crank = 0.0
    cur_wheel = 0.0

    # First pass: integrate forward distance & bass-driven cadence
    for f in range(n):
        t = f * dt
        bass = float(audio.bass_env[f])

        # Section-aware target speed & pedaling cadence
        if t < audio.t_road_merge:
            # Bars 1-12: gentle relaxed winding park path cruise
            target_spd = 3.8 + 0.8 * bass
            cadence_hz = 0.55 + 0.35 * bass
        elif t < audio.t_break_start - 2.0:
            # Bars 13-48: groovy road ride driven by bass amplitude
            target_spd = 4.8 + 3.6 * bass
            cadence_hz = 0.65 + 1.30 * bass
        elif t < audio.t_break_end - 1.0:
            # Bars 49-64: smoothly brake to a complete stop at the corner store!
            brake_u = _smoothstep(audio.t_break_start - 2.0, audio.t_break_start + 3.5, t)
            target_spd = (4.8 + 2.0 * bass) * (1.0 - brake_u)
            cadence_hz = 0.25 * (1.0 - brake_u)
        elif t < audio.t_outro_start:
            # Bars 65-84: push off energetically into the Deep Groove Climax!
            launch_u = _smoothstep(audio.t_break_end - 1.0, audio.t_break_end + 3.0, t)
            target_spd = (5.4 + 4.2 * bass) * launch_u
            cadence_hz = (0.85 + 1.45 * bass) * launch_u
        else:
            # Bars 85-96: relaxed late-night cruise tapering gently toward outro end
            outro_u = _smoothstep(audio.t_outro_start, audio.duration_sec, t)
            target_spd = (4.6 + 2.8 * bass) * (1.0 - 0.55 * outro_u)
            cadence_hz = (0.65 + 1.05 * bass) * (1.0 - 0.65 * outro_u)

        cur_spd += (target_spd - cur_spd) * min(1.0, dt * 2.8)
        if cur_spd < 0.02 and audio.t_break_start + 3.5 <= t <= audio.t_break_end - 1.2:
            cur_spd = 0.0

        cur_z += cur_spd * dt
        # Coast smoothly without pedaling when speed is gentle & bass is quiet, or stopped
        if cur_spd > 0.25:
            cur_crank += 2.0 * math.pi * cadence_hz * dt
            cur_wheel += (cur_spd / 0.36) * dt

        dist_z[f] = cur_z
        speed[f] = cur_spd
        crank_ang[f] = cur_crank
        wheel_ang[f] = cur_wheel

    # Key world Z landmarks derived directly from integrated ride distance
    f_merge0 = min(n - 1, int(round((audio.t_road_merge - 3.0) * FPS)))
    f_merge1 = min(n - 1, int(round((audio.t_road_merge + 5.0) * FPS)))
    z_merge_start = float(dist_z[f_merge0])
    z_merge_end = float(dist_z[f_merge1])

    f_stop_mid = min(n - 1, int(round((audio.t_break_start + 15.0) * FPS)))
    z_store = float(dist_z[f_stop_mid])

    # Second pass: lateral lane position, heading, water-bottle choreography, camera orbit, car
    for f in range(n):
        t = f * dt
        z = float(dist_z[f])
        cx = road_center_x(z, z_merge_start, z_merge_end)
        merge_u = _smoothstep(z_merge_start, z_merge_end, z)

        # Pull over gently onto the right curb at the corner store during breakdown
        pull_in = _smoothstep(audio.t_break_start - 2.0, audio.t_break_start + 3.5, t)
        pull_out = _smoothstep(audio.t_break_end - 0.8, audio.t_break_end + 3.2, t)
        curb_u = pull_in * (1.0 - pull_out)

        lane_offset = 1.95 * merge_u + 1.55 * curb_u
        bx = cx + lane_offset
        bike_x[f] = bx

        # Compute natural bike yaw tangent to path + gentle turn toward store curb when parked
        z_ahead = z + 0.8
        cx_ahead = road_center_x(z_ahead, z_merge_start, z_merge_end)
        path_yaw = math.atan2(cx_ahead - cx, 0.8)
        bike_yaw[f] = path_yaw + 0.16 * curb_u

        # Plant left foot cleanly on the ground while stopped at the store
        stopped_u = _smoothstep(audio.t_break_start + 2.8, audio.t_break_start + 4.4, t) * (
            1.0 - _smoothstep(audio.t_break_end - 2.2, audio.t_break_end - 0.4, t)
        )
        foot_down[f] = stopped_u

        # Smooth camera orbit closer & around front-right while taking water break
        cam_orbit[f] = _smoothstep(audio.t_break_start + 2.0, audio.t_break_start + 6.5, t) * (
            1.0 - _smoothstep(audio.t_break_end - 4.5, audio.t_break_end + 0.5, t)
        )

        # Water bottle drinking choreography (2:06 -> 2:34 inside 2:00-2:40 breakdown)
        tb = t - audio.t_break_start
        if 6.0 <= tb < 10.0:
            # Reach down to bike frame bottle cage (0 -> 1)
            drink_phase[f] = (tb - 6.0) / 4.0
        elif 10.0 <= tb < 15.0:
            # Lift bottle smoothly up to mouth (1 -> 2)
            drink_phase[f] = 1.0 + (tb - 10.0) / 5.0
            bottle_in_hand[f] = True
        elif 15.0 <= tb < 23.0:
            # Peaceful sip & pause holding bottle near chin (2 -> 3)
            drink_phase[f] = 2.0 + (tb - 15.0) / 8.0
            bottle_in_hand[f] = True
        elif 23.0 <= tb < 28.0:
            # Return bottle smoothly down into bike frame cage (3 -> 4)
            drink_phase[f] = 3.0 + (tb - 23.0) / 5.0
            bottle_in_hand[f] = True
        elif 28.0 <= tb < 32.0:
            # Return right hand cleanly to handlebar (4 -> 5, mapped back to 0)
            drink_phase[f] = 4.0 + (tb - 28.0) / 4.0
        else:
            drink_phase[f] = 0.0

        # Passing driverless car around Bars 24-36 (overtakes smoothly in left lane!)
        if audio.t_car_start <= t <= audio.t_car_end:
            u_car = (t - audio.t_car_start) / max(1e-4, audio.t_car_end - audio.t_car_start)
            # Approaches from 28u behind bike, passes cleanly at u~0.42, drives 65u ahead
            rel_z = -28.0 + 93.0 * u_car
            car_z[f] = z + rel_z

    return RideTimeline(
        dist_z=dist_z,
        speed=speed,
        bike_x=bike_x,
        bike_yaw=bike_yaw,
        crank_ang=crank_ang,
        wheel_ang=wheel_ang,
        foot_down=foot_down,
        drink_phase=drink_phase,
        bottle_in_hand=bottle_in_hand,
        cam_orbit=cam_orbit,
        car_z=car_z,
        z_merge_start=z_merge_start,
        z_merge_end=z_merge_end,
        z_store=z_store,
    )


# ---------------------------------------------------------------------------
# Low-Poly 3D Geometry Builders (Cyclist, Bike, Car, Corner Store, Roadside)
# ---------------------------------------------------------------------------


class PolyBatch:
    """Fast accumulator for world-space flat-shaded triangles + additive light quads."""

    def __init__(self) -> None:
        self.verts: list[tuple[float, float, float]] = []
        self.faces: list[tuple[int, int, int]] = []
        self.colors: list[tuple[float, float, float]] = []
        self.emissive: list[bool] = []
        self.ground_bias: list[float] = []
        # Additive light polygons: (list of 3D world pts, additive RGB tuple)
        self.lights: list[tuple[list[tuple[float, float, float]], tuple[int, int, int]]] = []

    def add_v(self, x: float, y: float, z: float) -> int:
        idx = len(self.verts)
        self.verts.append((float(x), float(y), float(z)))
        return idx

    def add_tri(
        self,
        a: int,
        b: int,
        c: int,
        color: tuple[float, float, float],
        emissive: bool = False,
        bias: float = 0.0,
    ) -> None:
        self.faces.append((a, b, c))
        self.colors.append(color)
        self.emissive.append(emissive)
        self.ground_bias.append(bias)

    def add_quad(
        self,
        a: int,
        b: int,
        c: int,
        d: int,
        color: tuple[float, float, float],
        emissive: bool = False,
        bias: float = 0.0,
    ) -> None:
        self.add_tri(a, b, c, color, emissive=emissive, bias=bias)
        self.add_tri(a, c, d, color, emissive=emissive, bias=bias)

    def add_box(
        self,
        cx: float,
        cy: float,
        cz: float,
        sx: float,
        sy: float,
        sz: float,
        color: tuple[float, float, float],
        emissive: bool = False,
        bias: float = 0.0,
    ) -> None:
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        v = [
            self.add_v(cx - hx, cy - hy, cz - hz),
            self.add_v(cx + hx, cy - hy, cz - hz),
            self.add_v(cx + hx, cy + hy, cz - hz),
            self.add_v(cx - hx, cy + hy, cz - hz),
            self.add_v(cx - hx, cy - hy, cz + hz),
            self.add_v(cx + hx, cy - hy, cz + hz),
            self.add_v(cx + hx, cy + hy, cz + hz),
            self.add_v(cx - hx, cy + hy, cz + hz),
        ]
        self.add_quad(v[0], v[1], v[2], v[3], color, emissive=emissive, bias=bias)  # back
        self.add_quad(v[4], v[7], v[6], v[5], color, emissive=emissive, bias=bias)  # front
        self.add_quad(v[0], v[3], v[7], v[4], color, emissive=emissive, bias=bias)  # left
        self.add_quad(v[1], v[5], v[6], v[2], color, emissive=emissive, bias=bias)  # right
        self.add_quad(v[3], v[2], v[6], v[7], color, emissive=emissive, bias=bias)  # top
        self.add_quad(v[0], v[4], v[5], v[1], color, emissive=emissive, bias=bias)  # bottom

    def add_tube(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        radius: float,
        color: tuple[float, float, float],
        emissive: bool = False,
    ) -> None:
        """Add a 4-sided low-poly prism connecting 3D points p0 -> p1."""
        a0 = np.array(p0, dtype=np.float32)
        a1 = np.array(p1, dtype=np.float32)
        axis = a1 - a0
        length = float(np.linalg.norm(axis))
        if length < 1e-4:
            return
        axis /= length
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(axis, ref))) > 0.92:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u = np.cross(axis, ref)
        u /= float(np.linalg.norm(u))
        v = np.cross(axis, u)

        offs = (u * radius, v * radius, -u * radius, -v * radius)
        r0 = [self.add_v(*(a0 + o)) for o in offs]
        r1 = [self.add_v(*(a1 + o)) for o in offs]
        for i in range(4):
            j = (i + 1) % 4
            self.add_quad(r0[i], r0[j], r1[j], r1[i], color, emissive=emissive)

    def add_cone(
        self,
        cx: float,
        y0: float,
        cz: float,
        y1: float,
        radius: float,
        sides: int,
        color: tuple[float, float, float],
    ) -> None:
        ring = [
            self.add_v(
                cx + radius * math.cos(2.0 * math.pi * i / sides),
                y0,
                cz + radius * math.sin(2.0 * math.pi * i / sides),
            )
            for i in range(sides)
        ]
        apex = self.add_v(cx, y1, cz)
        for i in range(sides):
            j = (i + 1) % sides
            self.add_tri(ring[i], ring[j], apex, color)

    def add_light_poly(
        self,
        pts: list[tuple[float, float, float]],
        rgb: tuple[int, int, int],
    ) -> None:
        self.lights.append((pts, rgb))


def _solve_2bone_ik(
    hip: tuple[float, float, float],
    foot: tuple[float, float, float],
    l1: float,
    l2: float,
    bend_forward_z: float = 1.0,
) -> tuple[float, float, float]:
    """Analytic 2-bone leg IK in the bike's YZ sagittal plane (returns knee 3D point)."""
    hx, hy, hz = hip
    fx, fy, fz = foot
    dy = fy - hy
    dz = fz - hz
    dist = math.hypot(dy, dz)
    max_reach = (l1 + l2) * 0.995
    min_reach = abs(l1 - l2) + 0.02
    d = max(min_reach, min(max_reach, dist))

    # Law of cosines for knee bend angle
    cos_a = max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    uy = dy / max(1e-5, dist)
    uz = dz / max(1e-5, dist)
    # Perpendicular pointing forward (+Z)
    py, pz = -uz * bend_forward_z, uy * bend_forward_z
    if pz < 0.0:
        py, pz = -py, -pz

    ky = hy + l1 * (uy * cos_a + py * sin_a)
    kz = hz + l1 * (uz * cos_a + pz * sin_a)
    kx = 0.5 * (hx + fx)
    return (kx, ky, kz)


def append_cyclist_and_bike(
    batch: PolyBatch,
    bx: float,
    bz: float,
    yaw: float,
    crank_ang: float,
    wheel_ang: float,
    foot_down: float,
    drink_phase: float,
    bottle_in_hand: bool,
    t_sec: float,
) -> None:
    """Append the articulated low-poly bicycle, rider, water bottle, & headlight cone."""
    cy, sy = math.cos(yaw), math.sin(yaw)

    def _to_world(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (bx + lx * cy + lz * sy, ly, bz - lx * sy + lz * cy)

    # Colors (rich dusk-readable palette)
    tire_c = (46, 50, 58)
    rim_c = (182, 190, 198)
    frame_c = (68, 178, 168)      # vintage mint-teal bike frame
    saddle_c = (84, 56, 42)
    jacket_c = (218, 134, 68)     # warm amber-ochre evening jacket
    pants_c = (62, 76, 108)       # slate denim trousers
    shoe_c = (214, 208, 196)
    skin_c = (224, 176, 144)
    helmet_c = (210, 82, 78)      # coral-red helmet
    pack_c = (78, 102, 86)        # forest backpack
    bottle_c = (76, 214, 242)     # bright cyan water bottle

    # 1) Spinning front & rear 10-sided polygon wheels + spokes
    wheel_r = 0.36
    wheel_n = 10
    for wz in (-0.56, 0.58):
        hub = _to_world(0.0, wheel_r, wz)
        pts_l = []
        pts_r = []
        for i in range(wheel_n):
            ang = wheel_ang + 2.0 * math.pi * i / wheel_n
            py = wheel_r + wheel_r * math.sin(ang)
            pz = wz + wheel_r * math.cos(ang)
            pts_l.append(batch.add_v(*_to_world(-0.045, py, pz)))
            pts_r.append(batch.add_v(*_to_world(0.045, py, pz)))
        for i in range(wheel_n):
            j = (i + 1) % wheel_n
            batch.add_quad(pts_l[i], pts_l[j], pts_r[j], pts_r[i], tire_c)
        # 5 rotating spokes per wheel
        for i in range(0, wheel_n, 2):
            ang = wheel_ang + 2.0 * math.pi * i / wheel_n
            rim_pt = _to_world(0.0, wheel_r + wheel_r * 0.88 * math.sin(ang), wz + wheel_r * 0.88 * math.cos(ang))
            batch.add_tube(hub, rim_pt, 0.011, rim_c)

    # 2) Bicycle Frame, Fork, Handlebars, Saddle, Rear Rack, & Lights
    bb = _to_world(0.0, 0.34, -0.04)          # bottom bracket
    rear_hub = _to_world(0.0, 0.36, -0.56)
    front_hub = _to_world(0.0, 0.36, 0.58)
    seat_top = _to_world(0.0, 0.88, -0.22)
    head_top = _to_world(0.0, 0.90, 0.42)
    head_bot = _to_world(0.0, 0.76, 0.45)
    stem_top = _to_world(0.0, 1.02, 0.38)
    bar_l = _to_world(-0.27, 1.01, 0.31)
    bar_r = _to_world(0.27, 1.01, 0.31)

    for p0, p1, rad, col in (
        (bb, seat_top, 0.024, frame_c),       # seat tube
        (bb, head_bot, 0.026, frame_c),       # down tube
        (seat_top, head_top, 0.022, frame_c), # top tube
        (bb, rear_hub, 0.018, frame_c),       # chain stay
        (seat_top, rear_hub, 0.018, frame_c), # seat stay
        (head_top, head_bot, 0.024, frame_c), # head tube
        (head_bot, front_hub, 0.020, frame_c),# front fork
        (head_top, stem_top, 0.018, rim_c),   # stem
        (stem_top, bar_l, 0.016, rim_c),      # left bar
        (stem_top, bar_r, 0.016, rim_c),      # right bar
        (seat_top, _to_world(0.0, 0.96, -0.25), 0.018, rim_c),  # seatpost
    ):
        batch.add_tube(p0, p1, rad, col)

    # Saddle & rear rack
    batch.add_tube(_to_world(0.0, 0.98, -0.34), _to_world(0.0, 0.98, -0.15), 0.048, saddle_c)
    rack_back = _to_world(0.0, 0.78, -0.68)
    batch.add_tube(_to_world(0.0, 0.78, -0.25), rack_back, 0.016, tire_c)
    batch.add_tube(rear_hub, rack_back, 0.014, tire_c)

    # Front warm-white headlight + pulsing red rear blinker
    lamp_pos = _to_world(0.0, 0.96, 0.45)
    batch.add_box(*lamp_pos, 0.08, 0.07, 0.08, (255, 246, 206), emissive=True)
    blink_on = math.sin(t_sec * 8.0) > -0.2
    tail_col = (255, 48, 48) if blink_on else (130, 30, 30)
    batch.add_box(*rack_back, 0.07, 0.06, 0.06, tail_col, emissive=blink_on)

    # Additive warm headlight beam cone fanning smoothly from front lamp onto road ahead
    beam_l0 = _to_world(-0.06, 0.94, 0.48)
    beam_r0 = _to_world(0.06, 0.94, 0.48)
    beam_l1 = _to_world(-1.25, 0.05, 7.2)
    beam_r1 = _to_world(1.25, 0.05, 7.2)
    batch.add_light_poly([beam_l0, beam_r0, beam_r1, beam_l1], (38, 34, 20))
    batch.add_light_poly(
        [
            _to_world(-0.18, 0.04, 0.9),
            _to_world(0.18, 0.04, 0.9),
            _to_world(1.05, 0.04, 6.8),
            _to_world(-1.05, 0.04, 6.8),
        ],
        (32, 28, 16),
    )
    if blink_on:
        batch.add_light_poly(
            [
                _to_world(-0.14, 0.86, -0.72),
                _to_world(0.14, 0.86, -0.72),
                _to_world(0.14, 0.68, -0.72),
                _to_world(-0.14, 0.68, -0.72),
            ],
            (95, 18, 18),
        )

    # 3) Articulated Rider (Torso, Backpack, Head/Helmet, Legs with 2-Bone IK, Arms)
    # Slight upright posture relaxation when stopped at corner store
    sit_up = foot_down * 0.14
    hip_l_local = (-0.11, 1.04, -0.24)
    hip_r_local = (0.11, 1.04, -0.24)
    sh_l_local = (-0.17, 1.48 + sit_up * 0.4, 0.04 - sit_up)
    sh_r_local = (0.17, 1.48 + sit_up * 0.4, 0.04 - sit_up)
    neck_local = (0.0, 1.56 + sit_up * 0.4, 0.07 - sit_up)

    # Head tilts slightly back when sipping water (drink_phase in [1.8, 2.9])
    sip_tilt = 0.0
    if 1.6 < drink_phase < 3.0:
        sip_tilt = math.sin(max(0.0, min(1.0, (drink_phase - 1.6) / 1.4)) * math.pi)
    head_local = (0.0, 1.72 + sit_up * 0.4 + 0.03 * sip_tilt, 0.10 - sit_up - 0.04 * sip_tilt)

    # Torso & backpack
    torso_bot = _to_world(0.0, 1.04, -0.24)
    torso_top = _to_world(*neck_local)
    batch.add_tube(torso_bot, torso_top, 0.145, jacket_c)
    pack_bot = _to_world(0.0, 1.12, -0.34)
    pack_top = _to_world(0.0, 1.46 + sit_up * 0.3, -0.14 - sit_up)
    batch.add_tube(pack_bot, pack_top, 0.11, pack_c)

    # Head & coral bike helmet
    head_w = _to_world(*head_local)
    batch.add_box(*head_w, 0.20, 0.21, 0.21, skin_c)
    helmet_w = _to_world(head_local[0], head_local[1] + 0.08, head_local[2] - 0.01)
    batch.add_box(*helmet_w, 0.24, 0.14, 0.26, helmet_c)

    # Pedals & Articulated Legs (2-bone analytic IK!)
    crank_r = 0.17
    ped_l_local = (-0.15, 0.34 + crank_r * math.sin(crank_ang), -0.04 + crank_r * math.cos(crank_ang))
    ped_r_local = (0.15, 0.34 - crank_r * math.sin(crank_ang), -0.04 - crank_r * math.cos(crank_ang))

    # Draw cranks
    batch.add_tube(bb, _to_world(*ped_l_local), 0.015, rim_c)
    batch.add_tube(bb, _to_world(*ped_r_local), 0.015, rim_c)

    # Left foot blends smoothly to planted ground stance when stopped at corner store
    ground_foot_l = (-0.28, 0.06, -0.10)
    foot_l_local = tuple(
        ped_l_local[i] * (1.0 - foot_down) + ground_foot_l[i] * foot_down for i in range(3)
    )
    knee_l_local = _solve_2bone_ik(hip_l_local, foot_l_local, 0.44, 0.44)
    knee_r_local = _solve_2bone_ik(hip_r_local, ped_r_local, 0.44, 0.44)

    for h_loc, k_loc, f_loc in (
        (hip_l_local, knee_l_local, foot_l_local),
        (hip_r_local, knee_r_local, ped_r_local),
    ):
        hw, kw, fw = _to_world(*h_loc), _to_world(*k_loc), _to_world(*f_loc)
        batch.add_tube(hw, kw, 0.068, pants_c)
        batch.add_tube(kw, fw, 0.054, pants_c)
        batch.add_box(*fw, 0.09, 0.07, 0.17, shoe_c)

    # Left arm always grips left handlebar
    bar_l_local = (-0.27, 1.01, 0.31)
    bar_r_local = (0.27, 1.01, 0.31)
    elbow_l_local = (-0.25, 1.22, 0.14)
    batch.add_tube(_to_world(*sh_l_local), _to_world(*elbow_l_local), 0.048, jacket_c)
    batch.add_tube(_to_world(*elbow_l_local), _to_world(*bar_l_local), 0.040, jacket_c)
    batch.add_box(*_to_world(*bar_l_local), 0.07, 0.07, 0.08, skin_c)

    # Water Bottle Cage location on bike downtube & Right Arm Drinking Animation!
    cage_local = (0.04, 0.59, 0.21)
    mouth_local = (0.06, 1.62 + sit_up * 0.4, 0.22 - sit_up)
    rest_hold_local = (0.19, 1.24 + sit_up * 0.3, 0.22 - sit_up)

    if drink_phase <= 0.0 or drink_phase >= 5.0:
        hand_r_local = bar_r_local
    elif drink_phase < 1.0:
        u = drink_phase
        hand_r_local = tuple(bar_r_local[i] * (1.0 - u) + cage_local[i] * u for i in range(3))
    elif drink_phase < 2.0:
        u = drink_phase - 1.0
        hand_r_local = tuple(cage_local[i] * (1.0 - u) + mouth_local[i] * u for i in range(3))
    elif drink_phase < 3.0:
        # Hold at mouth for first half (sipping), then lower slightly to peaceful rest hold
        u = max(0.0, (drink_phase - 2.45) / 0.55)
        hand_r_local = tuple(mouth_local[i] * (1.0 - u) + rest_hold_local[i] * u for i in range(3))
    elif drink_phase < 4.0:
        u = drink_phase - 3.0
        hand_r_local = tuple(rest_hold_local[i] * (1.0 - u) + cage_local[i] * u for i in range(3))
    else:
        u = drink_phase - 4.0
        hand_r_local = tuple(cage_local[i] * (1.0 - u) + bar_r_local[i] * u for i in range(3))

    elbow_r_local = (
        0.5 * (sh_r_local[0] + hand_r_local[0]) + 0.08,
        0.5 * (sh_r_local[1] + hand_r_local[1]) - 0.08,
        0.5 * (sh_r_local[2] + hand_r_local[2]) - 0.04,
    )
    batch.add_tube(_to_world(*sh_r_local), _to_world(*elbow_r_local), 0.048, jacket_c)
    batch.add_tube(_to_world(*elbow_r_local), _to_world(*hand_r_local), 0.040, jacket_c)
    batch.add_box(*_to_world(*hand_r_local), 0.07, 0.07, 0.08, skin_c)

    # Bright turquoise water bottle (either clipped to bike downtube OR held in right hand!)
    if bottle_in_hand:
        b_p0 = _to_world(hand_r_local[0], hand_r_local[1] - 0.06, hand_r_local[2] + 0.02)
        b_p1 = _to_world(
            hand_r_local[0] - 0.02 * sip_tilt,
            hand_r_local[1] + 0.14 - 0.04 * sip_tilt,
            hand_r_local[2] - 0.08 * sip_tilt,
        )
    else:
        b_p0 = _to_world(0.0, 0.51, 0.14)
        b_p1 = _to_world(0.0, 0.67, 0.25)
    batch.add_tube(b_p0, b_p1, 0.042, bottle_c)
    batch.add_box(*b_p1, 0.06, 0.05, 0.06, (238, 244, 248))


def append_passing_car(
    batch: PolyBatch,
    cx: float,
    cz: float,
    yaw: float,
    wheel_ang: float,
) -> None:
    """Append the driverless low-poly evening sedan with bright headlight cones & taillights."""
    cy, sy = math.cos(yaw), math.sin(yaw)

    def _w(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (cx + lx * cy + lz * sy, ly, cz - lx * sy + lz * cy)

    body_c = (78, 92, 118)
    roof_c = (64, 76, 102)
    glass_c = (44, 52, 74)
    wheel_c = (34, 36, 42)

    # Lower chassis & tapered upper cabin (driverless tinted windows)
    batch.add_box(*_w(0.0, 0.62, 0.0), 1.92, 0.68, 4.35, body_c)
    batch.add_box(*_w(0.0, 1.18, -0.18), 1.62, 0.54, 2.25, roof_c)
    batch.add_box(*_w(0.0, 1.17, 0.94), 1.54, 0.44, 0.10, glass_c)
    batch.add_box(*_w(0.0, 1.17, -1.30), 1.54, 0.44, 0.10, glass_c)

    # 4 low-poly wheels
    for wx in (-0.96, 0.96):
        for wz in (-1.32, 1.32):
            batch.add_box(*_w(wx, 0.36, wz), 0.26, 0.64, 0.64, wheel_c)
            # Spinning hub highlight
            sp_y = 0.36 + 0.18 * math.sin(wheel_ang)
            sp_z = wz + 0.18 * math.cos(wheel_ang)
            batch.add_box(*_w(wx * 1.05, sp_y, sp_z), 0.10, 0.12, 0.12, (170, 178, 190))

    # Bright warm headlights & glowing red taillights
    for lx in (-0.68, 0.68):
        batch.add_box(*_w(lx, 0.68, 2.18), 0.34, 0.18, 0.08, (255, 250, 220), emissive=True)
        batch.add_box(*_w(lx, 0.72, -2.18), 0.38, 0.18, 0.08, (255, 44, 48), emissive=True)
        # Dual bright additive headlight beams sweeping across evening asphalt!
        batch.add_light_poly(
            [
                _w(lx - 0.16, 0.66, 2.22),
                _w(lx + 0.16, 0.66, 2.22),
                _w(lx + 1.45, 0.06, 14.5),
                _w(lx - 1.45, 0.06, 14.5),
            ],
            (72, 68, 44),
        )
        # Asphalt reflection cone
        batch.add_light_poly(
            [
                _w(lx - 0.35, 0.04, 2.6),
                _w(lx + 0.35, 0.04, 2.6),
                _w(lx + 1.60, 0.04, 15.0),
                _w(lx - 1.60, 0.04, 15.0),
            ],
            (54, 50, 32),
        )
        # Red taillight halo
        batch.add_light_poly(
            [
                _w(lx - 0.30, 0.88, -2.26),
                _w(lx + 0.30, 0.88, -2.26),
                _w(lx + 0.30, 0.56, -2.26),
                _w(lx - 0.30, 0.56, -2.26),
            ],
            (110, 16, 18),
        )


def append_corner_store(
    batch: PolyBatch,
    road_cx: float,
    z_store: float,
) -> None:
    """Append the cozy, illuminated low-poly corner store on the right side of the road."""
    # Positioned right along the sidewalk curb where the rider stops (road_cx + 3.55)
    sx = road_cx + 7.2
    sz = z_store + 0.8

    wall_c = (212, 184, 152)       # warm evening stucco
    trim_c = (158, 76, 68)         # cozy terracotta trim
    roof_c = (94, 72, 84)
    sidewalk_c = (138, 134, 140)
    win_glow = (255, 224, 146)     # warm glowing storefront interior
    sign_bg = (42, 48, 86)

    # Raised concrete sidewalk apron connecting right curb to storefront
    v0 = batch.add_v(road_cx + 3.65, 0.04, sz - 5.2)
    v1 = batch.add_v(sx - 2.3, 0.04, sz - 5.2)
    v2 = batch.add_v(sx - 2.3, 0.04, sz + 5.2)
    v3 = batch.add_v(road_cx + 3.65, 0.04, sz + 5.2)
    batch.add_quad(v0, v1, v2, v3, sidewalk_c, bias=40.0)

    # Main corner store building & roof parapet (depth bias ensures clean sort behind cyclist)
    batch.add_box(sx, 2.0, sz, 4.8, 4.0, 8.2, wall_c, bias=18.0)
    batch.add_box(sx - 0.15, 4.18, sz, 5.2, 0.42, 8.6, roof_c, bias=17.0)
    batch.add_box(sx - 2.45, 3.68, sz, 0.20, 0.30, 8.3, trim_c, bias=16.0)

    # Glowing storefront windows & glass entry door facing the road (-X side)
    batch.add_box(sx - 2.42, 1.72, sz - 2.15, 0.14, 1.85, 2.55, win_glow, emissive=True, bias=15.0)
    batch.add_box(sx - 2.42, 1.72, sz + 2.15, 0.14, 1.85, 2.55, win_glow, emissive=True, bias=15.0)
    batch.add_box(sx - 2.42, 1.45, sz, 0.14, 2.45, 1.25, (255, 236, 178), emissive=True, bias=15.0)

    # Striped red & cream low-poly awning over storefront
    for i in range(6):
        az = sz - 3.25 + i * 1.30
        col = (212, 68, 64) if i % 2 == 0 else (244, 234, 212)
        p0 = batch.add_v(sx - 2.42, 3.05, az - 0.65)
        p1 = batch.add_v(sx - 2.42, 3.05, az + 0.65)
        p2 = batch.add_v(sx - 3.65, 2.58, az + 0.65)
        p3 = batch.add_v(sx - 3.65, 2.58, az - 0.65)
        batch.add_quad(p0, p1, p2, p3, col, bias=13.0)

    # Illuminated colorful storefront sign above awning
    batch.add_box(sx - 2.52, 3.62, sz, 0.24, 0.78, 5.6, sign_bg, emissive=True, bias=14.0)
    sign_blocks = (
        (-2.0, (255, 118, 128)),
        (-1.1, (255, 212, 92)),
        (-0.2, (92, 232, 198)),
        (0.7, (255, 162, 86)),
        (1.6, (124, 206, 255)),
    )
    for dz, col in sign_blocks:
        batch.add_box(sx - 2.66, 3.62, sz + dz, 0.08, 0.42, 0.66, col, emissive=True, bias=13.5)

    # Glowing outdoor soda cooler & cozy wooden bench on sidewalk
    batch.add_box(sx - 2.85, 0.85, sz + 3.25, 0.75, 1.65, 0.95, (218, 68, 72), bias=10.0)
    batch.add_box(sx - 3.25, 1.00, sz + 3.25, 0.08, 1.10, 0.72, (186, 238, 255), emissive=True, bias=9.5)
    # Wooden bench
    batch.add_box(sx - 2.95, 0.48, sz - 2.6, 0.56, 0.12, 1.9, (152, 102, 66), bias=10.0)
    batch.add_box(sx - 2.70, 0.80, sz - 2.6, 0.10, 0.56, 1.9, (138, 92, 58), bias=10.5)
    batch.add_box(sx - 2.95, 0.24, sz - 3.35, 0.48, 0.44, 0.12, (82, 64, 54), bias=10.5)
    batch.add_box(sx - 2.95, 0.24, sz - 1.85, 0.48, 0.44, 0.12, (82, 64, 54), bias=10.5)

    # Warm golden additive window light spilling onto sidewalk & parked cyclist!
    batch.add_light_poly(
        [
            (sx - 2.50, 2.45, sz - 3.4),
            (sx - 2.50, 2.45, sz + 3.4),
            (road_cx + 3.2, 0.06, sz + 4.4),
            (road_cx + 3.2, 0.06, sz - 4.4),
        ],
        (68, 52, 24),
    )


def append_road_and_scenery(
    batch: PolyBatch,
    timeline: RideTimeline,
    cam_z: float,
    t_sec: float,
    bass_pulse: float,
) -> None:
    """Stream road/path segments, fences, swaying tall grass, bushes, trees, & streetlamps."""
    z_m0, z_m1 = timeline.z_merge_start, timeline.z_merge_end
    z_store = timeline.z_store

    # Stream road/path slices from slightly behind camera to 72u ahead
    step = 4.0
    z_start = math.floor((cam_z - 8.0) / step) * step
    z_end = z_start + 80.0

    # Evening palette colors (clearly visible in twilight)
    meadow_a = (62, 86, 68)
    meadow_b = (56, 78, 64)
    path_c = (132, 114, 96)       # warm evening park path
    road_c = (68, 72, 84)         # twilight asphalt road
    dash_c = (232, 198, 96)       # warm yellow center dashes
    edge_c = (196, 200, 206)      # white shoulder lines
    fence_c = (128, 98, 74)       # wooden fence posts/rails
    bush_c = (52, 92, 64)
    tree_trunk = (92, 68, 54)
    tree_leaf = (46, 84, 66)
    grass_c = (78, 116, 74)
    pole_c = (94, 100, 112)

    z = z_start
    seg_idx = int(round(z / step))
    while z < z_end:
        z0 = z
        z1 = z + step
        cx0 = road_center_x(z0, z_m0, z_m1)
        cx1 = road_center_x(z1, z_m0, z_m1)
        w0 = road_width_at(z0, z_m0, z_m1) * 0.5
        w1 = road_width_at(z1, z_m0, z_m1) * 0.5
        road_blend = _smoothstep(z_m0, z_m1, z0)

        # Blend path color smoothly into evening asphalt road color
        surf_col = tuple(path_c[i] * (1.0 - road_blend) + road_c[i] * road_blend for i in range(3))

        # Ground verges extending wide left & right
        g_col = meadow_a if seg_idx % 2 == 0 else meadow_b
        vl_far0 = batch.add_v(cx0 - 26.0, 0.0, z0)
        vl_in0 = batch.add_v(cx0 - w0, 0.0, z0)
        vl_in1 = batch.add_v(cx1 - w1, 0.0, z1)
        vl_far1 = batch.add_v(cx1 - 26.0, 0.0, z1)
        batch.add_quad(vl_far0, vl_in0, vl_in1, vl_far1, g_col, bias=120.0)

        vr_in0 = batch.add_v(cx0 + w0, 0.0, z0)
        vr_far0 = batch.add_v(cx0 + 26.0, 0.0, z0)
        vr_far1 = batch.add_v(cx1 + 26.0, 0.0, z1)
        vr_in1 = batch.add_v(cx1 + w1, 0.0, z1)
        batch.add_quad(vr_in0, vr_far0, vr_far1, vr_in1, g_col, bias=120.0)

        # Path / Road surface quad
        p0 = batch.add_v(cx0 - w0, 0.015, z0)
        p1 = batch.add_v(cx0 + w0, 0.015, z0)
        p2 = batch.add_v(cx1 + w1, 0.015, z1)
        p3 = batch.add_v(cx1 - w1, 0.015, z1)
        batch.add_quad(p0, p1, p2, p3, surf_col, bias=90.0)

        # Two-lane road markings (dashed center line + white shoulders once merged onto road)
        if road_blend > 0.55:
            if seg_idx % 2 == 0:
                d0 = batch.add_v(cx0 - 0.11, 0.028, z0 + 0.6)
                d1 = batch.add_v(cx0 + 0.11, 0.028, z0 + 0.6)
                d2 = batch.add_v(cx1 + 0.11, 0.028, z1 - 0.6)
                d3 = batch.add_v(cx1 - 0.11, 0.028, z1 - 0.6)
                batch.add_quad(d0, d1, d2, d3, dash_c, bias=70.0)
            for side in (-1.0, 1.0):
                e0 = batch.add_v(cx0 + side * (w0 - 0.25), 0.026, z0)
                e1 = batch.add_v(cx0 + side * (w0 - 0.12), 0.026, z0)
                e2 = batch.add_v(cx1 + side * (w1 - 0.12), 0.026, z1)
                e3 = batch.add_v(cx1 + side * (w1 - 0.25), 0.026, z1)
                batch.add_quad(e0, e1, e2, e3, edge_c, bias=72.0)

        # Skip right-side fences/bushes directly in front of the corner store apron
        near_store = abs(z0 - z_store) < 7.5

        # Wooden roadside fences (both sides on park path; continuous low wooden fence along road)
        for side in (-1.0, 1.0):
            if side > 0.0 and near_store:
                continue
            fx0 = cx0 + side * (w0 + 0.75)
            fx1 = cx1 + side * (w1 + 0.75)
            batch.add_tube((fx0, 0.0, z0), (fx0, 0.88, z0), 0.055, fence_c)
            batch.add_tube((fx0, 0.72, z0), (fx1, 0.72, z1), 0.036, fence_c)
            batch.add_tube((fx0, 0.36, z0), (fx1, 0.36, z1), 0.032, fence_c)

        # Deterministic roadside swaying tall grass tufts, bushes, & low-poly trees
        h = (seg_idx * 2654435761) & 0xFFFFFFFF
        sway = (0.10 + 0.06 * bass_pulse) * math.sin(t_sec * 1.8 + seg_idx * 0.7)

        for side_i, side in enumerate((-1.0, 1.0)):
            if side > 0.0 and near_store:
                continue
            sub_h = (h >> (side_i * 7)) & 0xFF
            # Swaying tall grass clusters right beside the fence
            gx = cx0 + side * (w0 + 1.15 + (sub_h % 5) * 0.18)
            gz = z0 + 1.4
            g0 = batch.add_v(gx - 0.16, 0.0, gz)
            g1 = batch.add_v(gx + 0.16, 0.0, gz)
            gt = batch.add_v(gx + sway, 0.55 + (sub_h % 3) * 0.12, gz + sway * 0.4)
            batch.add_tri(g0, g1, gt, grass_c)

            # Low-poly rounded bushes
            if sub_h % 3 == 0:
                bx_p = cx0 + side * (w0 + 1.85 + (sub_h % 4) * 0.35)
                batch.add_cone(bx_p, 0.0, z0 + 2.0, 0.95, 0.72, 5, bush_c)

            # Evening low-poly trees framing the path & road
            if (seg_idx + side_i * 2) % 4 == 0:
                tx = cx0 + side * (w0 + 3.4 + (sub_h % 5) * 0.85)
                sc = 0.85 + (sub_h % 4) * 0.18
                batch.add_tube((tx, 0.0, z0 + 1.0), (tx, 1.7 * sc, z0 + 1.0), 0.18 * sc, tree_trunk)
                batch.add_cone(tx + sway * 0.5, 1.3 * sc, z0 + 1.0, 3.4 * sc, 1.25 * sc, 6, tree_leaf)
                batch.add_cone(tx + sway * 0.9, 2.4 * sc, z0 + 1.0, 4.5 * sc, 0.92 * sc, 6, (54, 96, 74))

        # Warm glowing evening streetlamps along the road (every 24 units once merged)
        if road_blend > 0.65 and seg_idx % 6 == 0 and not near_store:
            lamp_side = -1.0 if (seg_idx // 6) % 2 == 0 else 1.0
            lx = cx0 + lamp_side * (w0 + 0.55)
            arm_x = cx0 + lamp_side * (w0 - 0.85)
            batch.add_tube((lx, 0.0, z0), (lx, 4.6, z0), 0.08, pole_c)
            batch.add_tube((lx, 4.55, z0), (arm_x, 4.65, z0), 0.06, pole_c)
            batch.add_box(arm_x, 4.52, z0, 0.36, 0.16, 0.24, (255, 224, 152), emissive=True)
            # Additive warm amber streetlamp glow pool on the evening road
            batch.add_light_poly(
                [
                    (arm_x - 0.20, 4.46, z0),
                    (arm_x + 0.20, 4.46, z0),
                    (arm_x + 1.75, 0.05, z0 + 1.8),
                    (arm_x - 1.75, 0.05, z0 - 1.8),
                ],
                (44, 34, 16),
            )

        z = z1
        seg_idx += 1

    # Place the illuminated Corner Store whenever within view distance of z_store
    if -14.0 <= (z_store - cam_z) <= 84.0:
        store_road_cx = road_center_x(z_store, z_m0, z_m1)
        append_corner_store(batch, store_road_cx, z_store)


# ---------------------------------------------------------------------------
# 480x360 Dusk 3D Software Renderer
# ---------------------------------------------------------------------------


class EveningBikeRenderer:
    """Vectorized 480x360 flat-shaded 3D dusk renderer with additive lighting."""

    def __init__(self, pygame_mod, audio: RideAudioData, timeline: RideTimeline) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.timeline = timeline
        self.canvas = pygame_mod.Surface((NATIVE_W, NATIVE_H))
        self.light_surf = pygame_mod.Surface((NATIVE_W, NATIVE_H))
        # Fixed evening star coordinates in upper twilight sky
        rng = np.random.default_rng(1996)
        self.stars = [
            (int(rng.integers(10, NATIVE_W - 10)), int(rng.integers(8, 105)), int(rng.integers(160, 245)))
            for _ in range(38)
        ]

    def _sky_palette(self, t_sec: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Rich twilight blue/violet -> sunset-amber/rose horizon evolving gently across 4:00."""
        prog = float(np.clip(t_sec / max(1.0, self.audio.duration_sec), 0.0, 1.0))
        zenith = np.array([44, 52, 110], dtype=np.float32) * (1.0 - 0.32 * prog) + np.array(
            [18, 22, 54], dtype=np.float32
        ) * (0.32 * prog)
        mid_sky = np.array([118, 84, 138], dtype=np.float32) * (1.0 - 0.28 * prog) + np.array(
            [62, 52, 98], dtype=np.float32
        ) * (0.28 * prog)
        horizon = np.array([234, 146, 106], dtype=np.float32) * (1.0 - 0.30 * prog) + np.array(
            [148, 98, 118], dtype=np.float32
        ) * (0.30 * prog)
        fog = 0.55 * horizon + 0.45 * mid_sky
        return zenith, mid_sky, horizon, fog

    def _draw_twilight_sky(
        self,
        zenith: np.ndarray,
        mid_sky: np.ndarray,
        horizon: np.ndarray,
        t_sec: float,
    ) -> None:
        """Draw rich banded evening twilight sky, moon, twinkling stars, & distant hills."""
        hor_y = 188
        band_h = 4
        for y in range(0, hor_y, band_h):
            u = y / float(hor_y)
            if u < 0.55:
                k = u / 0.55
                col = zenith * (1.0 - k) + mid_sky * k
            else:
                k = (u - 0.55) / 0.45
                col = mid_sky * (1.0 - k) + horizon * k
            self.pg.draw.rect(self.canvas, (int(col[0]), int(col[1]), int(col[2])), (0, y, NATIVE_W, band_h))
        # Fill lower ground backdrop in dark twilight asphalt/meadow tone so near-plane never peeks orange
        self.pg.draw.rect(self.canvas, (52, 58, 66), (0, hor_y, NATIVE_W, NATIVE_H - hor_y))

        # Twinkling evening stars & crisp crescent moon matched to sky gradient at moon_y
        for idx, (sx, sy, br) in enumerate(self.stars):
            twinkle = 0.72 + 0.28 * math.sin(t_sec * 2.2 + idx * 1.7)
            val = int(br * twinkle)
            self.canvas.set_at((sx, sy), (val, val, min(255, val + 18)))

        moon_x, moon_y = 92, 56
        k_moon = (moon_y / float(hor_y)) / 0.55
        sky_at_moon = zenith * (1.0 - k_moon) + mid_sky * k_moon
        self.pg.draw.circle(self.canvas, (248, 240, 210), (moon_x, moon_y), 11)
        self.pg.draw.circle(
            self.canvas,
            (int(sky_at_moon[0]), int(sky_at_moon[1]), int(sky_at_moon[2])),
            (moon_x + 5, moon_y - 2),
            10,
        )

        # Soft distant twilight hillside silhouette & tiny evening town lights on horizon
        hill_col = (52, 48, 76)
        hill_pts = [(0, hor_y + 6)]
        for hx in range(0, NATIVE_W + 24, 24):
            hy = hor_y - 12 - int(10 * math.sin(hx * 0.018 + 0.6) + 6 * math.cos(hx * 0.042))
            hill_pts.append((hx, hy))
        hill_pts.append((NATIVE_W, hor_y + 6))
        self.pg.draw.polygon(self.canvas, hill_col, hill_pts)

        # Distant twinkling evening town lights during second half of ride
        if t_sec > 90.0:
            for i in range(18):
                lx = (i * 29 + 14) % NATIVE_W
                ly = hor_y - 4 - (i % 4) * 3
                glow = (255, 206, 130) if i % 3 != 0 else (188, 218, 255)
                self.pg.draw.rect(self.canvas, glow, (lx, ly, 2, 2))

    def _camera_for_frame(self, f: int) -> tuple[np.ndarray, np.ndarray]:
        """Smooth third-person chase camera that orbits closer at the corner store."""
        bx = float(self.timeline.bike_x[f])
        bz = float(self.timeline.dist_z[f])
        yaw = float(self.timeline.bike_yaw[f])
        orb = float(self.timeline.cam_orbit[f])
        t = f / float(FPS)

        # Standard third-person chase offset (slightly behind and to the left-rear)
        chase_off = np.array([-1.55 + 0.25 * math.sin(t * 0.25), 2.15, -4.45], dtype=np.float32)
        # Corner store break framing: cozy postcard 3/4 view showing cyclist sipping + full storefront!
        store_off = np.array([-5.10, 2.30, -2.55], dtype=np.float32)

        off = chase_off * (1.0 - orb) + store_off * orb
        cy, sy = math.cos(yaw), math.sin(yaw)
        cam_pos = np.array(
            [bx + off[0] * cy + off[2] * sy, off[1], bz - off[0] * sy + off[2] * cy],
            dtype=np.float32,
        )

        # Look slightly ahead on the road while riding; frame rider + full glowing store during break
        target_chase = np.array([bx + 1.8 * sy, 1.32, bz + 3.2 * cy], dtype=np.float32)
        target_store = np.array([bx + 1.55, 1.95, bz + 0.65], dtype=np.float32)
        target = target_chase * (1.0 - orb) + target_store * orb

        fwd = target - cam_pos
        fwd /= float(np.linalg.norm(fwd))
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(up_w, fwd)
        right /= float(np.linalg.norm(right))
        up = np.cross(fwd, right)
        rot = np.stack((right, up, fwd), axis=0).astype(np.float32)
        return cam_pos, rot

    def render_frame(self, frame_idx: int):
        """Render frame_idx onto the 480x360 Surface and return it."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t = f / float(FPS)

        zenith, mid_sky, horizon, fog_col = self._sky_palette(t)
        self._draw_twilight_sky(zenith, mid_sky, horizon, t)

        cam_pos, cam_rot = self._camera_for_frame(f)
        batch = PolyBatch()

        # 1) Road, winding path, fences, swaying grass, bushes, trees, streetlamps & corner store
        append_road_and_scenery(batch, self.timeline, float(cam_pos[2]), t, float(self.audio.bass_pulse[f]))

        # 2) Passing driverless car around Bars 24-36
        cz = float(self.timeline.car_z[f])
        if not math.isnan(cz):
            c_road_x = road_center_x(cz, self.timeline.z_merge_start, self.timeline.z_merge_end)
            c_road_ahead = road_center_x(cz + 1.0, self.timeline.z_merge_start, self.timeline.z_merge_end)
            c_yaw = math.atan2(c_road_ahead - c_road_x, 1.0)
            append_passing_car(batch, c_road_x - 1.85, cz, c_yaw, t * 18.0)

        # 3) Articulated low-poly cyclist & bike
        append_cyclist_and_bike(
            batch,
            bx=float(self.timeline.bike_x[f]),
            bz=float(self.timeline.dist_z[f]),
            yaw=float(self.timeline.bike_yaw[f]),
            crank_ang=float(self.timeline.crank_ang[f]),
            wheel_ang=float(self.timeline.wheel_ang[f]),
            foot_down=float(self.timeline.foot_down[f]),
            drink_phase=float(self.timeline.drink_phase[f]),
            bottle_in_hand=bool(self.timeline.bottle_in_hand[f]),
            t_sec=t,
        )

        # 4) Vectorized 3D projection, directional dusk shading, distance haze & painter's sort
        verts = np.array(batch.verts, dtype=np.float32)
        faces = np.array(batch.faces, dtype=np.int32)
        colors = np.array(batch.colors, dtype=np.float32)
        emissive = np.array(batch.emissive, dtype=bool)
        bias = np.array(batch.ground_bias, dtype=np.float32)

        cam_v = (verts - cam_pos) @ cam_rot.T
        tri_v = cam_v[faces]

        valid = tri_v[:, :, 2].min(axis=1) > 0.35
        w_tri = verts[faces]
        normals = np.cross(w_tri[:, 1] - w_tri[:, 0], w_tri[:, 2] - w_tri[:, 0])
        n_len = np.linalg.norm(normals, axis=1, keepdims=True)
        valid &= (n_len[:, 0] > 1e-6)

        tri_v = tri_v[valid]
        normals = normals[valid] / n_len[valid]
        colors = colors[valid]
        emissive = emissive[valid]
        bias = bias[valid]

        focal = 390.0
        zs = tri_v[:, :, 2]
        sx = (tri_v[:, :, 0] / zs) * focal + (NATIVE_W * 0.5)
        sy = -(tri_v[:, :, 1] / zs) * focal + (NATIVE_H * 0.5)

        in_view = (
            (sx.max(axis=1) >= -16)
            & (sx.min(axis=1) <= NATIVE_W + 16)
            & (sy.max(axis=1) >= -16)
            & (sy.min(axis=1) <= NATIVE_H + 16)
        )
        tri_v = tri_v[in_view]
        normals = normals[in_view]
        colors = colors[in_view]
        emissive = emissive[in_view]
        bias = bias[in_view]
        sx = sx[in_view]
        sy = sy[in_view]

        # Soft dusk illumination (high ambient so evening scenery stays crisp & readable)
        ndotl = np.abs(normals @ SUN_DIR)
        shade = np.where(emissive, 1.0, 0.52 + 0.54 * ndotl)[:, np.newaxis]
        warm_tint = np.where(
            emissive[:, np.newaxis],
            np.array([1.0, 1.0, 1.0], dtype=np.float32),
            np.array([1.03, 0.96, 0.96], dtype=np.float32),
        )
        lit = colors * shade * warm_tint

        depths = tri_v[:, :, 2].mean(axis=1)
        fog_f = np.clip((depths - 14.0) / 56.0, 0.0, 0.85)[:, np.newaxis]
        fog_f = np.where(emissive[:, np.newaxis], fog_f * 0.35, fog_f)
        final_rgb = np.clip(lit * (1.0 - fog_f) + fog_col * fog_f, 0.0, 255.0).astype(np.uint8)

        order = np.argsort(-(depths + bias))
        sx_i = np.round(sx).astype(np.int32)
        sy_i = np.round(sy).astype(np.int32)
        draw_poly = self.pg.draw.polygon
        canvas = self.canvas
        for idx in order:
            c = final_rgb[idx]
            pts = (
                (int(sx_i[idx, 0]), int(sy_i[idx, 0])),
                (int(sx_i[idx, 1]), int(sy_i[idx, 1])),
                (int(sx_i[idx, 2]), int(sy_i[idx, 2])),
            )
            draw_poly(canvas, (int(c[0]), int(c[1]), int(c[2])), pts)

        # 5) Additive light cones & glows pass (headlights, streetlamps, storefront windows)
        if batch.lights:
            self.light_surf.fill((0, 0, 0))
            for pts_w, rgb in batch.lights:
                arr_w = np.array(pts_w, dtype=np.float32)
                arr_c = (arr_w - cam_pos) @ cam_rot.T
                if np.all(arr_c[:, 2] > 0.35):
                    lx = np.round((arr_c[:, 0] / arr_c[:, 2]) * focal + NATIVE_W * 0.5).astype(np.int32)
                    ly = np.round(-(arr_c[:, 1] / arr_c[:, 2]) * focal + NATIVE_H * 0.5).astype(np.int32)
                    draw_poly(self.light_surf, rgb, [(int(x), int(y)) for x, y in zip(lx, ly)])
            canvas.blit(self.light_surf, (0, 0), special_flags=self.pg.BLEND_RGB_ADD)

        return canvas


# ---------------------------------------------------------------------------
# Dual Mode Entrypoints: Live Preview (--visualize) & Offline Export (--export-video)
# ---------------------------------------------------------------------------


def _load_ride_pipeline(
    pygame_mod,
    track_name: str = "evening_bike_ride",
) -> tuple[EveningBikeRenderer, np.ndarray, int, Path]:
    """Load master.wav, optional stem_bass.wav, arrangement_map.json, & pre-simulate."""
    wav_path = track_master_wav(track_name)
    map_path = track_map_path(track_name)
    if not wav_path.exists() or not map_path.exists():
        raise FileNotFoundError(
            f"Missing {wav_path} or {map_path}; render first with: "
            f"python3 main.py --track {track_name} --stems"
        )
    with map_path.open(encoding="utf-8") as fh:
        amap = json.load(fh)
    stereo, master_mono, sr = load_wav_stereo_mono(wav_path)

    bass_stem_path = track_output_dir(track_name) / "stem_bass.wav"
    bass_mono = None
    if bass_stem_path.exists():
        _, bass_mono, _ = load_wav_stereo_mono(bass_stem_path)

    audio_data = extract_ride_audio_data(master_mono, sr, amap, bass_mono=bass_mono)
    timeline = simulate_ride(audio_data)
    renderer = EveningBikeRenderer(pygame_mod, audio_data, timeline)
    return renderer, stereo, sr, wav_path


def run_visualizer(track_name: str = "evening_bike_ride") -> int:
    """Launch 960x720 live preview synced to output/<track>/master.wav."""
    import pygame

    from player import Deck

    try:
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 1024)
        pygame.init()
        renderer, stereo, sr, _ = _load_ride_pipeline(pygame, track_name)
    except FileNotFoundError as exc:
        print(exc)
        return 1

    screen = pygame.display.set_mode((PREVIEW_W, PREVIEW_H))
    pygame.display.set_caption(f"Evening Bike Ride — Low-Poly 3D Visualizer ({NATIVE_W}x{NATIVE_H})")
    clock = pygame.time.Clock()
    deck = Deck(pygame, stereo, sample_rate=sr)
    deck.play()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    deck.toggle()
                elif event.key == pygame.K_LEFT:
                    cur_s = deck.current_sample() / float(sr)
                    deck.seek_seconds(max(0.0, cur_s - 5.0))
                elif event.key == pygame.K_RIGHT:
                    cur_s = deck.current_sample() / float(sr)
                    deck.seek_seconds(min(renderer.audio.duration_sec - 0.1, cur_s + 5.0))

        cur_sample = deck.current_sample()
        if deck.playing and cur_sample >= deck.total:
            deck.pause()
            deck.pos = 0
        frame_idx = min(renderer.audio.total_frames - 1, int((cur_sample / float(sr)) * FPS))

        canvas = renderer.render_frame(frame_idx)
        pygame.transform.scale(canvas, (PREVIEW_W, PREVIEW_H), screen)
        pygame.display.flip()
        clock.tick(FPS)

    deck.pause()
    pygame.quit()
    return 0


def export_video(
    track_name: str = "evening_bike_ride",
    output_path: Path | None = None,
    max_duration: float | None = None,
) -> int:
    """Deterministically render 30 FPS frames at 1280x960 and pipe into ffmpeg MP4."""
    if shutil.which("ffmpeg") is None:
        print("Error: ffmpeg is not installed or not found on PATH.")
        return 1

    if "DISPLAY" not in os.environ and "SDL_VIDEODRIVER" not in os.environ:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    import pygame

    pygame.init()
    try:
        renderer, _, _, wav_path = _load_ride_pipeline(pygame, track_name)
    except FileNotFoundError as exc:
        print(exc)
        pygame.quit()
        return 1

    out_dir = track_output_dir(track_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = output_path if output_path is not None else (out_dir / f"{track_name}.mp4")

    total_frames = renderer.audio.total_frames
    if max_duration is not None and max_duration > 0.0:
        total_frames = min(total_frames, max(1, int(round(max_duration * FPS))))

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{EXPORT_W}x{EXPORT_H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "320k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]

    print(
        f"Exporting {mp4_path} ({EXPORT_W}x{EXPORT_H} @ {FPS} FPS, "
        f"{total_frames} frames / {format_timestamp(total_frames / float(FPS))})..."
    )
    scaled_surf = pygame.Surface((EXPORT_W, EXPORT_H))
    t_start = time.monotonic()

    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        try:
            for frame_idx in range(total_frames):
                canvas = renderer.render_frame(frame_idx)
                pygame.transform.scale(canvas, (EXPORT_W, EXPORT_H), scaled_surf)
                proc.stdin.write(pygame.image.tobytes(scaled_surf, "RGB"))

                if frame_idx % 30 == 0 or frame_idx == total_frames - 1:
                    done = frame_idx + 1
                    pct = 100.0 * done / float(total_frames)
                    elapsed = max(0.001, time.monotonic() - t_start)
                    fps_rate = done / elapsed
                    eta = (total_frames - done) / max(0.1, fps_rate)
                    bar_w = 28
                    filled = int(bar_w * done / float(total_frames))
                    prog_bar = "#" * filled + "-" * (bar_w - filled)
                    sys.stdout.write(
                        f"\r  [{prog_bar}] {pct:5.1f}%  {done:4d}/{total_frames}  "
                        f"{fps_rate:5.1f} fps  ETA {int(eta):3d}s "
                    )
                    sys.stdout.flush()
        finally:
            proc.stdin.close()
        ret = proc.wait()

    print()
    pygame.quit()
    if ret != 0:
        print(f"ffmpeg failed with exit code {ret}")
        return ret

    size_mb = mp4_path.stat().st_size / (1024.0 * 1024.0)
    elapsed_total = time.monotonic() - t_start
    print(f"Wrote video: {mp4_path} ({size_mb:.1f} MB) in {elapsed_total:.1f}s")
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Low-poly 3D Evening Bike Ride visualizer & ffmpeg MP4 exporter."
    )
    parser.add_argument(
        "--track", default="evening_bike_ride", help="Track name (default: evening_bike_ride)"
    )
    parser.add_argument(
        "--export-video",
        action="store_true",
        help="Export 1280x960 30 FPS MP4 via ffmpeg instead of live preview.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration cap in seconds for quick export tests.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint when running visualizer_evening_bike_ride.py directly."""
    args = _parse_args(argv)
    if args.export_video:
        return export_video(track_name=args.track, max_duration=args.duration)
    return run_visualizer(track_name=args.track)


if __name__ == "__main__":
    sys.exit(main())
