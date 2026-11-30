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

# World road geometry constants
PATH_HALF_W: float = 1.45
ROAD_HALF_W: float = 4.0       # full 8.0-unit two-lane evening road
LANE_OFFSET: float = 2.0       # right lane at Z_INTER - 2.0, passing lane at Z_INTER + 2.0
TURN_RADIUS: float = 6.5       # smooth 90-degree right-turn radius onto eastbound road

# Directional warm sunset-horizon light (soft evening twilight, never pitch black)
SUN_DIR: np.ndarray = np.array([0.62, 0.56, 0.55], dtype=np.float32)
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
    t_car_end: float            # Bar 37 (1:30)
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
# Narrative Choreography & Physics Simulation (T-Intersection + Car Lane-Pass)
# ---------------------------------------------------------------------------


@dataclass
class RideTimeline:
    """Pre-integrated 30 FPS bicycle, rider, camera, car, and T-intersection state."""

    arc_s: np.ndarray           # (F,) cumulative forward travel distance
    speed: np.ndarray           # (F,) instantaneous forward speed (u/s)
    bike_x: np.ndarray          # (F,) world X position
    bike_z: np.ndarray          # (F,) world Z position
    bike_yaw: np.ndarray        # (F,) heading yaw (0 = +Z park path, +pi/2 = +X road)
    bike_roll: np.ndarray       # (F,) inward lean angle (radians) during right turn
    cam_yaw: np.ndarray         # (F,) smoothly damped chase camera yaw
    cam_roll: np.ndarray        # (F,) subtle chase camera banking through right turn
    crank_ang: np.ndarray       # (F,) pedal crank angle (decreasing => forward at top!)
    wheel_ang: np.ndarray       # (F,) wheel spin angle (decreasing => forward at top!)
    foot_down: np.ndarray       # (F,) [0..1] left foot planted on ground when stopped
    drink_phase: np.ndarray     # (F,) [0..5] water bottle reach/sip/return animation
    bottle_in_hand: np.ndarray  # (F,) bool whether water bottle is in rider's hand
    cam_orbit: np.ndarray       # (F,) [0..1] camera orbit blend at corner store
    car_x: np.ndarray           # (F,) passing car world X (NaN when off-stage)
    car_z: np.ndarray           # (F,) passing car world Z (NaN when off-stage)
    car_yaw: np.ndarray         # (F,) passing car heading yaw
    car_signal: np.ndarray      # (F,) -1=left blinker, 0=off, +1=right blinker
    z_inter: float              # world Z center of perpendicular east-west two-lane road
    x_store: float              # world X where the illuminated corner store stands


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    u = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return u * u * (3.0 - 2.0 * u)


def park_path_center_x(z: float, z_straighten_start: float, z_turn_entry: float) -> float:
    """Gentle meandering S-curve on the park path tapering smoothly to X=0 before the T-junction."""
    taper = 1.0 - _smoothstep(z_straighten_start, z_turn_entry, z)
    return (2.2 * math.sin(z * 0.052) + 0.9 * math.cos(z * 0.024)) * taper


def simulate_ride(audio: RideAudioData) -> RideTimeline:
    """Integrate forward pedaling, T-intersection 90° right turn, car pass, & store stop."""
    n = audio.total_frames
    dt = 1.0 / float(FPS)

    arc_s = np.zeros(n, dtype=np.float32)
    speed = np.zeros(n, dtype=np.float32)
    bike_x = np.zeros(n, dtype=np.float32)
    bike_z = np.zeros(n, dtype=np.float32)
    bike_yaw = np.zeros(n, dtype=np.float32)
    bike_roll = np.zeros(n, dtype=np.float32)
    cam_yaw = np.zeros(n, dtype=np.float32)
    cam_roll = np.zeros(n, dtype=np.float32)
    crank_ang = np.zeros(n, dtype=np.float32)
    wheel_ang = np.zeros(n, dtype=np.float32)
    foot_down = np.zeros(n, dtype=np.float32)
    drink_phase = np.zeros(n, dtype=np.float32)
    bottle_in_hand = np.zeros(n, dtype=bool)
    cam_orbit = np.zeros(n, dtype=np.float32)
    car_x = np.full(n, np.nan, dtype=np.float32)
    car_z = np.full(n, np.nan, dtype=np.float32)
    car_yaw = np.full(n, math.pi * 0.5, dtype=np.float32)
    car_signal = np.zeros(n, dtype=np.int8)

    cur_s = 0.0
    cur_spd = 3.2
    cur_crank = 0.0
    cur_wheel = 0.0

    # Pass 1: integrate forward arc distance, speed, and FORWARD-directed crank/wheel angles
    # Note: In our YZ circle parametrization y = yc + R*sin(a), z = zc + R*cos(a),
    # dz/dt = -R*sin(a) * da/dt, so da/dt < 0 moves the top (sin=+1) FORWARD (+Z)
    # and the bottom (sin=-1) BACKWARD (-Z), matching real forward cycling!
    for f in range(n):
        t = f * dt
        bass = float(audio.bass_env[f])

        if t < audio.t_road_merge - 3.0:
            # Bars 1-11: relaxed winding park path cruise
            target_spd = 3.8 + 0.8 * bass
            cadence_hz = 0.55 + 0.35 * bass
        elif t < audio.t_road_merge + 1.5:
            # Bars 11-13: ease slightly into the 90-degree right turn at the T-intersection
            target_spd = 3.4 + 0.6 * bass
            cadence_hz = 0.40 + 0.25 * bass
        elif t < audio.t_break_start - 2.0:
            # Bars 13-48: groovy two-lane road ride driven by bass amplitude
            target_spd = 4.8 + 3.6 * bass
            cadence_hz = 0.65 + 1.30 * bass
        elif t < audio.t_break_end - 1.0:
            # Bars 49-64: brake smoothly to a stop at the corner store
            brake_u = _smoothstep(audio.t_break_start - 2.0, audio.t_break_start + 3.5, t)
            target_spd = (4.8 + 2.0 * bass) * (1.0 - brake_u)
            cadence_hz = 0.25 * (1.0 - brake_u)
        elif t < audio.t_outro_start:
            # Bars 65-84: push off energetically into the Deep Groove Climax
            launch_u = _smoothstep(audio.t_break_end - 1.0, audio.t_break_end + 3.0, t)
            target_spd = (5.4 + 4.2 * bass) * launch_u
            cadence_hz = (0.85 + 1.45 * bass) * launch_u
        else:
            # Bars 85-96: relaxed late-night outro coast
            outro_u = _smoothstep(audio.t_outro_start, audio.duration_sec, t)
            target_spd = (4.6 + 2.8 * bass) * (1.0 - 0.55 * outro_u)
            cadence_hz = (0.65 + 1.05 * bass) * (1.0 - 0.65 * outro_u)

        cur_spd += (target_spd - cur_spd) * min(1.0, dt * 2.8)
        if cur_spd < 0.02 and audio.t_break_start + 3.5 <= t <= audio.t_break_end - 1.2:
            cur_spd = 0.0

        cur_s += cur_spd * dt
        if cur_spd > 0.25:
            # Negative angular velocity => top of stroke & wheel rim move FORWARD (+Z)!
            cur_crank -= 2.0 * math.pi * cadence_hz * dt
            cur_wheel -= (cur_spd / 0.36) * dt

        arc_s[f] = cur_s
        speed[f] = cur_spd
        crank_ang[f] = cur_crank
        wheel_ang[f] = cur_wheel

    # Place the 90-degree T-intersection right turn squarely across Bars 11-14 (~27s - 31s)
    f_turn_start = min(n - 1, int(round((audio.t_road_merge - 2.6) * FPS)))
    s_turn_start = float(arc_s[f_turn_start])
    turn_arc_len = 0.5 * math.pi * TURN_RADIUS
    s_turn_end = s_turn_start + turn_arc_len

    # Road centerline Z sits TURN_RADIUS + LANE_OFFSET ahead of s_turn_start so the quarter-circle
    # tangent at theta = pi/2 lands EXACTLY on the right-hand lane (Z = z_inter - LANE_OFFSET)!
    z_inter = s_turn_start + TURN_RADIUS + LANE_OFFSET
    z_straighten_start = max(10.0, s_turn_start - 18.0)

    # Corner store stands at the exact eastbound X where the cyclist stops during Breakdown
    f_stop_mid = min(n - 1, int(round((audio.t_break_start + 15.0) * FPS)))
    x_store = TURN_RADIUS + max(0.0, float(arc_s[f_stop_mid]) - s_turn_end)

    # Pass 2: compute 2D world (x, z), yaw, lean/roll, smooth camera tracking, drink & car pass
    cur_cam_yaw = 0.0
    cur_cam_roll = 0.0

    for f in range(n):
        t = f * dt
        s = float(arc_s[f])

        # Corner store pull-over onto south/right curb (Z = z_inter - 3.65)
        pull_in = _smoothstep(audio.t_break_start - 2.0, audio.t_break_start + 3.5, t)
        pull_out = _smoothstep(audio.t_break_end - 0.8, audio.t_break_end + 3.2, t)
        curb_u = pull_in * (1.0 - pull_out)

        if s < s_turn_start:
            # Segment 1: winding park path (+Z)
            bx = park_path_center_x(s, z_straighten_start, s_turn_start)
            bz = s
            bx_ahead = park_path_center_x(min(s_turn_start, s + 0.8), z_straighten_start, s_turn_start)
            byaw = math.atan2(bx_ahead - bx, 0.8)
            broll = 0.0
        elif s <= s_turn_end:
            # Segment 2: smooth 90-degree right turn (theta: 0 -> +pi/2) onto eastbound road
            theta = (s - s_turn_start) / TURN_RADIUS
            bx = TURN_RADIUS * (1.0 - math.cos(theta))
            bz = s_turn_start + TURN_RADIUS * math.sin(theta)
            byaw = theta
            # Natural inward right lean peaking mid-corner (~12 degrees)
            broll = 0.21 * math.sin(theta * 2.0)
        else:
            # Segment 3: continuous eastbound two-lane evening road (+X)
            bx = TURN_RADIUS + (s - s_turn_end)
            bz = (z_inter - LANE_OFFSET) - 1.65 * curb_u
            # Gentle steering angle when pulling toward/away from corner store curb
            curb_rate = (
                _smoothstep(audio.t_break_start - 2.0, audio.t_break_start + 3.5, t + 0.2)
                - pull_in
            ) - (
                _smoothstep(audio.t_break_end - 0.8, audio.t_break_end + 3.2, t + 0.2)
                - pull_out
            )
            byaw = math.pi * 0.5 + float(np.clip(curb_rate * 2.2, -0.25, 0.25)) + 0.14 * curb_u
            broll = 0.0

        bike_x[f] = bx
        bike_z[f] = bz
        bike_yaw[f] = byaw
        bike_roll[f] = broll

        # Smooth chase camera yaw & subtle banking follow through the 90-degree right turn
        if f == 0:
            cur_cam_yaw = byaw
        else:
            cur_cam_yaw += (byaw - cur_cam_yaw) * min(1.0, dt * 3.2)
        target_cam_roll = broll * 0.35
        cur_cam_roll += (target_cam_roll - cur_cam_roll) * min(1.0, dt * 4.0)
        cam_yaw[f] = cur_cam_yaw
        cam_roll[f] = cur_cam_roll

        # Left foot planted on curb while stopped at store
        stopped_u = _smoothstep(audio.t_break_start + 2.8, audio.t_break_start + 4.4, t) * (
            1.0 - _smoothstep(audio.t_break_end - 2.2, audio.t_break_end - 0.4, t)
        )
        foot_down[f] = stopped_u

        # Smooth camera orbit closer at corner store
        cam_orbit[f] = _smoothstep(audio.t_break_start + 2.0, audio.t_break_start + 6.5, t) * (
            1.0 - _smoothstep(audio.t_break_end - 4.5, audio.t_break_end + 0.5, t)
        )

        # Water bottle drinking choreography (2:06 -> 2:34)
        tb = t - audio.t_break_start
        if 6.0 <= tb < 10.0:
            drink_phase[f] = (tb - 6.0) / 4.0
        elif 10.0 <= tb < 15.0:
            drink_phase[f] = 1.0 + (tb - 10.0) / 5.0
            bottle_in_hand[f] = True
        elif 15.0 <= tb < 23.0:
            drink_phase[f] = 2.0 + (tb - 15.0) / 8.0
            bottle_in_hand[f] = True
        elif 23.0 <= tb < 28.0:
            drink_phase[f] = 3.0 + (tb - 23.0) / 5.0
            bottle_in_hand[f] = True
        elif 28.0 <= tb < 32.0:
            drink_phase[f] = 4.0 + (tb - 28.0) / 4.0
        else:
            drink_phase[f] = 0.0

        # Realistic passing car around Bars 24-36:
        # 1) Approaches behind cyclist in RIGHT lane (z_inter - 2.0)
        # 2) Signals left & steers smoothly into LEFT passing lane (z_inter + 2.0)
        # 3) Overtakes cyclist cleanly with 4u clearance
        # 4) Signals right & merges smoothly back into RIGHT lane (z_inter - 2.0) ahead!
        if audio.t_car_start <= t <= audio.t_car_end and s > s_turn_end + 15.0:
            u_car = (t - audio.t_car_start) / max(1e-4, audio.t_car_end - audio.t_car_start)
            rel_x = -34.0 + 108.0 * u_car
            cx_car = bx + rel_x

            # Smooth lane-change envelope: 0 = right lane, 1 = left passing lane
            move_left = _smoothstep(-16.0, -5.0, rel_x)
            merge_right = _smoothstep(10.0, 24.0, rel_x)
            pass_lane_u = move_left * (1.0 - merge_right)

            cz_car = (z_inter - LANE_OFFSET) + (2.0 * LANE_OFFSET) * pass_lane_u
            # Analytical lateral slope dz/dx for realistic car steering yaw during lane shifts
            eps = 0.25
            u_next = _smoothstep(-16.0, -5.0, rel_x + eps) * (1.0 - _smoothstep(10.0, 24.0, rel_x + eps))
            dz_dx = ((2.0 * LANE_OFFSET) * (u_next - pass_lane_u)) / eps
            # Heading along +X is yaw = pi/2; steering toward +Z (left) decreases yaw slightly
            cyaw_car = math.pi * 0.5 - math.atan(dz_dx)

            car_x[f] = cx_car
            car_z[f] = cz_car
            car_yaw[f] = cyaw_car
            if -20.0 <= rel_x <= -5.0:
                car_signal[f] = -1  # left turn signal
            elif 8.5 <= rel_x <= 24.0:
                car_signal[f] = 1   # right turn signal

    return RideTimeline(
        arc_s=arc_s,
        speed=speed,
        bike_x=bike_x,
        bike_z=bike_z,
        bike_yaw=bike_yaw,
        bike_roll=bike_roll,
        cam_yaw=cam_yaw,
        cam_roll=cam_roll,
        crank_ang=crank_ang,
        wheel_ang=wheel_ang,
        foot_down=foot_down,
        drink_phase=drink_phase,
        bottle_in_hand=bottle_in_hand,
        cam_orbit=cam_orbit,
        car_x=car_x,
        car_z=car_z,
        car_yaw=car_yaw,
        car_signal=car_signal,
        z_inter=z_inter,
        x_store=x_store,
    )


# ---------------------------------------------------------------------------
# Low-Poly 3D Geometry Builders (Cyclist, Bike, Car, Corner Store, T-Junction)
# ---------------------------------------------------------------------------


class PolyBatch:
    """Fast accumulator for world-space flat-shaded triangles + additive light quads."""

    def __init__(self) -> None:
        self.verts: list[tuple[float, float, float]] = []
        self.faces: list[tuple[int, int, int]] = []
        self.colors: list[tuple[float, float, float]] = []
        self.emissive: list[bool] = []
        self.ground_bias: list[float] = []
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
        self.add_quad(v[0], v[1], v[2], v[3], color, emissive=emissive, bias=bias)
        self.add_quad(v[4], v[7], v[6], v[5], color, emissive=emissive, bias=bias)
        self.add_quad(v[0], v[3], v[7], v[4], color, emissive=emissive, bias=bias)
        self.add_quad(v[1], v[5], v[6], v[2], color, emissive=emissive, bias=bias)
        self.add_quad(v[3], v[2], v[6], v[7], color, emissive=emissive, bias=bias)
        self.add_quad(v[0], v[4], v[5], v[1], color, emissive=emissive, bias=bias)

    def add_oriented_box(
        self,
        to_world,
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
        """Add an oriented box defined in local coordinates via to_world(lx, ly, lz)."""
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        corners = (
            (cx - hx, cy - hy, cz - hz),
            (cx + hx, cy - hy, cz - hz),
            (cx + hx, cy + hy, cz - hz),
            (cx - hx, cy + hy, cz - hz),
            (cx - hx, cy - hy, cz + hz),
            (cx + hx, cy - hy, cz + hz),
            (cx + hx, cy + hy, cz + hz),
            (cx - hx, cy + hy, cz + hz),
        )
        v = [self.add_v(*to_world(*pt)) for pt in corners]
        self.add_quad(v[0], v[1], v[2], v[3], color, emissive=emissive, bias=bias)
        self.add_quad(v[4], v[7], v[6], v[5], color, emissive=emissive, bias=bias)
        self.add_quad(v[0], v[3], v[7], v[4], color, emissive=emissive, bias=bias)
        self.add_quad(v[1], v[5], v[6], v[2], color, emissive=emissive, bias=bias)
        self.add_quad(v[3], v[2], v[6], v[7], color, emissive=emissive, bias=bias)
        self.add_quad(v[0], v[4], v[5], v[1], color, emissive=emissive, bias=bias)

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

    cos_a = max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    uy = dy / max(1e-5, dist)
    uz = dz / max(1e-5, dist)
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
    roll: float,
    crank_ang: float,
    wheel_ang: float,
    foot_down: float,
    drink_phase: float,
    bottle_in_hand: bool,
    t_sec: float,
) -> None:
    """Append articulated bicycle, rider, water bottle & headlight beam (with lean/roll)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)

    def _to_world(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        # Roll around bottom contact axis (Z) when banking into right turn, then yaw around Y
        rx = lx * cr + ly * sr
        ry = -lx * sr + ly * cr
        return (bx + rx * cy + lz * sy, max(0.02, ry), bz - rx * sy + lz * cy)

    tire_c = (46, 50, 58)
    rim_c = (182, 190, 198)
    frame_c = (68, 178, 168)
    saddle_c = (84, 56, 42)
    jacket_c = (218, 134, 68)
    pants_c = (62, 76, 108)
    shoe_c = (214, 208, 196)
    skin_c = (224, 176, 144)
    helmet_c = (210, 82, 78)
    pack_c = (78, 102, 86)
    bottle_c = (76, 214, 242)

    # 1) Spinning front & rear 10-sided polygon wheels + spokes (forward rotation!)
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
        for i in range(0, wheel_n, 2):
            ang = wheel_ang + 2.0 * math.pi * i / wheel_n
            rim_pt = _to_world(
                0.0, wheel_r + wheel_r * 0.88 * math.sin(ang), wz + wheel_r * 0.88 * math.cos(ang)
            )
            batch.add_tube(hub, rim_pt, 0.011, rim_c)

    # 2) Bicycle Frame, Fork, Handlebars, Saddle, Rear Rack, & Lights
    bb = _to_world(0.0, 0.34, -0.04)
    rear_hub = _to_world(0.0, 0.36, -0.56)
    front_hub = _to_world(0.0, 0.36, 0.58)
    seat_top = _to_world(0.0, 0.88, -0.22)
    head_top = _to_world(0.0, 0.90, 0.42)
    head_bot = _to_world(0.0, 0.76, 0.45)
    stem_top = _to_world(0.0, 1.02, 0.38)
    bar_l = _to_world(-0.27, 1.01, 0.31)
    bar_r = _to_world(0.27, 1.01, 0.31)

    for p0, p1, rad, col in (
        (bb, seat_top, 0.024, frame_c),
        (bb, head_bot, 0.026, frame_c),
        (seat_top, head_top, 0.022, frame_c),
        (bb, rear_hub, 0.018, frame_c),
        (seat_top, rear_hub, 0.018, frame_c),
        (head_top, head_bot, 0.024, frame_c),
        (head_bot, front_hub, 0.020, frame_c),
        (head_top, stem_top, 0.018, rim_c),
        (stem_top, bar_l, 0.016, rim_c),
        (stem_top, bar_r, 0.016, rim_c),
        (seat_top, _to_world(0.0, 0.96, -0.25), 0.018, rim_c),
    ):
        batch.add_tube(p0, p1, rad, col)

    batch.add_tube(_to_world(0.0, 0.98, -0.34), _to_world(0.0, 0.98, -0.15), 0.048, saddle_c)
    rack_back = _to_world(0.0, 0.78, -0.68)
    batch.add_tube(_to_world(0.0, 0.78, -0.25), rack_back, 0.016, tire_c)
    batch.add_tube(rear_hub, rack_back, 0.014, tire_c)

    # Front warm-white headlight & pulsing red rear blinker
    batch.add_oriented_box(_to_world, 0.0, 0.96, 0.45, 0.08, 0.07, 0.08, (255, 246, 206), emissive=True)
    blink_on = math.sin(t_sec * 8.0) > -0.2
    tail_col = (255, 48, 48) if blink_on else (130, 30, 30)
    batch.add_oriented_box(_to_world, 0.0, 0.78, -0.68, 0.07, 0.06, 0.06, tail_col, emissive=blink_on)

    # Additive warm headlight beam cone fanning smoothly onto road ahead
    batch.add_light_poly(
        [
            _to_world(-0.06, 0.94, 0.48),
            _to_world(0.06, 0.94, 0.48),
            _to_world(1.25, 0.05, 7.2),
            _to_world(-1.25, 0.05, 7.2),
        ],
        (38, 34, 20),
    )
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

    # 3) Articulated Rider (Torso, Backpack, Head/Helmet, Legs with Forward Pedaling IK, Arms)
    sit_up = foot_down * 0.14
    hip_l_local = (-0.11, 1.04, -0.24)
    hip_r_local = (0.11, 1.04, -0.24)
    sh_l_local = (-0.17, 1.48 + sit_up * 0.4, 0.04 - sit_up)
    sh_r_local = (0.17, 1.48 + sit_up * 0.4, 0.04 - sit_up)
    neck_local = (0.0, 1.56 + sit_up * 0.4, 0.07 - sit_up)

    sip_tilt = 0.0
    if 1.6 < drink_phase < 3.0:
        sip_tilt = math.sin(max(0.0, min(1.0, (drink_phase - 1.6) / 1.4)) * math.pi)
    head_local = (0.0, 1.72 + sit_up * 0.4 + 0.03 * sip_tilt, 0.10 - sit_up - 0.04 * sip_tilt)

    batch.add_tube(_to_world(0.0, 1.04, -0.24), _to_world(*neck_local), 0.145, jacket_c)
    batch.add_tube(
        _to_world(0.0, 1.12, -0.34),
        _to_world(0.0, 1.46 + sit_up * 0.3, -0.14 - sit_up),
        0.11,
        pack_c,
    )
    batch.add_oriented_box(_to_world, *head_local, 0.20, 0.21, 0.21, skin_c)
    batch.add_oriented_box(
        _to_world, head_local[0], head_local[1] + 0.08, head_local[2] - 0.01, 0.24, 0.14, 0.26, helmet_c
    )

    # Pedals: crank_ang decreases over time => top of stroke moves FORWARD (+Z), bottom BACKWARD (-Z)
    crank_r = 0.17
    ped_l_local = (-0.15, 0.34 + crank_r * math.sin(crank_ang), -0.04 + crank_r * math.cos(crank_ang))
    ped_r_local = (0.15, 0.34 - crank_r * math.sin(crank_ang), -0.04 - crank_r * math.cos(crank_ang))
    batch.add_tube(bb, _to_world(*ped_l_local), 0.015, rim_c)
    batch.add_tube(bb, _to_world(*ped_r_local), 0.015, rim_c)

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
        batch.add_tube(_to_world(*h_loc), _to_world(*k_loc), 0.068, pants_c)
        batch.add_tube(_to_world(*k_loc), _to_world(*f_loc), 0.054, pants_c)
        batch.add_oriented_box(_to_world, *f_loc, 0.09, 0.07, 0.17, shoe_c)

    # Left arm grips left handlebar
    bar_l_local = (-0.27, 1.01, 0.31)
    bar_r_local = (0.27, 1.01, 0.31)
    elbow_l_local = (-0.25, 1.22, 0.14)
    batch.add_tube(_to_world(*sh_l_local), _to_world(*elbow_l_local), 0.048, jacket_c)
    batch.add_tube(_to_world(*elbow_l_local), _to_world(*bar_l_local), 0.040, jacket_c)
    batch.add_oriented_box(_to_world, *bar_l_local, 0.07, 0.07, 0.08, skin_c)

    # Right arm water bottle drinking choreography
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
    batch.add_oriented_box(_to_world, *hand_r_local, 0.07, 0.07, 0.08, skin_c)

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
    turn_signal: int,
    t_sec: float,
) -> None:
    """Append oriented driverless low-poly sedan with headlights, taillights & turn signals."""
    cy, sy = math.cos(yaw), math.sin(yaw)

    def _w(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (cx + lx * cy + lz * sy, ly, cz - lx * sy + lz * cy)

    body_c = (78, 92, 118)
    roof_c = (64, 76, 102)
    glass_c = (44, 52, 74)
    wheel_c = (34, 36, 42)

    # Properly oriented car body & tinted cabin following lane-change yaw!
    batch.add_oriented_box(_w, 0.0, 0.62, 0.0, 1.92, 0.68, 4.35, body_c)
    batch.add_oriented_box(_w, 0.0, 1.18, -0.18, 1.62, 0.54, 2.25, roof_c)
    batch.add_oriented_box(_w, 0.0, 1.17, 0.94, 1.54, 0.44, 0.10, glass_c)
    batch.add_oriented_box(_w, 0.0, 1.17, -1.30, 1.54, 0.44, 0.10, glass_c)

    for wx in (-0.96, 0.96):
        for wz in (-1.32, 1.32):
            batch.add_oriented_box(_w, wx, 0.36, wz, 0.26, 0.64, 0.64, wheel_c)
            sp_y = 0.36 + 0.18 * math.sin(wheel_ang)
            sp_z = wz + 0.18 * math.cos(wheel_ang)
            batch.add_oriented_box(_w, wx * 1.05, sp_y, sp_z, 0.10, 0.12, 0.12, (170, 178, 190))

    sig_flash = math.sin(t_sec * 11.0) > 0.0
    for lx in (-0.68, 0.68):
        batch.add_oriented_box(_w, lx, 0.68, 2.18, 0.34, 0.18, 0.08, (255, 250, 220), emissive=True)
        batch.add_oriented_box(_w, lx, 0.72, -2.18, 0.38, 0.18, 0.08, (255, 44, 48), emissive=True)

        # Amber turn signal indicator during left pass & right merge-back
        if sig_flash and ((turn_signal < 0 and lx < 0) or (turn_signal > 0 and lx > 0)):
            batch.add_oriented_box(_w, lx * 1.18, 0.72, -2.19, 0.16, 0.16, 0.08, (255, 196, 36), emissive=True)
            batch.add_oriented_box(_w, lx * 1.18, 0.68, 2.19, 0.16, 0.16, 0.08, (255, 196, 36), emissive=True)

        # Dual bright additive headlight cones sweeping across the asphalt
        batch.add_light_poly(
            [
                _w(lx - 0.16, 0.66, 2.22),
                _w(lx + 0.16, 0.66, 2.22),
                _w(lx + 1.45, 0.06, 14.5),
                _w(lx - 1.45, 0.06, 14.5),
            ],
            (72, 68, 44),
        )
        batch.add_light_poly(
            [
                _w(lx - 0.35, 0.04, 2.6),
                _w(lx + 0.35, 0.04, 2.6),
                _w(lx + 1.60, 0.04, 15.0),
                _w(lx - 1.60, 0.04, 15.0),
            ],
            (54, 50, 32),
        )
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
    x_store: float,
    z_inter: float,
) -> None:
    """Append the cozy illuminated corner store along the south/right curb of the +X road."""
    # Store stands on the right (south, -Z) side of the eastbound (+X) road, facing +Z!
    sx = x_store + 0.8
    sz = z_inter - 7.4

    wall_c = (212, 184, 152)
    trim_c = (158, 76, 68)
    roof_c = (94, 72, 84)
    sidewalk_c = (138, 134, 140)
    win_glow = (255, 224, 146)
    sign_bg = (42, 48, 86)

    # Raised concrete sidewalk apron connecting south curb (z_inter - 3.9) to storefront (sz + 2.4)
    v0 = batch.add_v(sx - 5.2, 0.04, z_inter - 3.85)
    v1 = batch.add_v(sx + 5.2, 0.04, z_inter - 3.85)
    v2 = batch.add_v(sx + 5.2, 0.04, sz + 2.3)
    v3 = batch.add_v(sx - 5.2, 0.04, sz + 2.3)
    batch.add_quad(v0, v1, v2, v3, sidewalk_c, bias=40.0)

    # Main corner store building & roof parapet (front wall faces +Z at z = sz + 2.4)
    batch.add_box(sx, 2.0, sz, 8.2, 4.0, 4.8, wall_c, bias=18.0)
    batch.add_box(sx, 4.18, sz + 0.15, 8.6, 0.42, 5.2, roof_c, bias=17.0)
    batch.add_box(sx, 3.68, sz + 2.45, 8.3, 0.30, 0.20, trim_c, bias=16.0)

    # Glowing storefront windows & glass entry door facing the road (+Z)
    batch.add_box(sx - 2.15, 1.72, sz + 2.42, 2.55, 1.85, 0.14, win_glow, emissive=True, bias=15.0)
    batch.add_box(sx + 2.15, 1.72, sz + 2.42, 2.55, 1.85, 0.14, win_glow, emissive=True, bias=15.0)
    batch.add_box(sx, 1.45, sz + 2.42, 1.25, 2.45, 0.14, (255, 236, 178), emissive=True, bias=15.0)

    # Striped red & cream low-poly awning sloping outward toward +Z
    for i in range(6):
        ax = sx - 3.25 + i * 1.30
        col = (212, 68, 64) if i % 2 == 0 else (244, 234, 212)
        p0 = batch.add_v(ax - 0.65, 3.05, sz + 2.42)
        p1 = batch.add_v(ax + 0.65, 3.05, sz + 2.42)
        p2 = batch.add_v(ax + 0.65, 2.58, sz + 3.65)
        p3 = batch.add_v(ax - 0.65, 2.58, sz + 3.65)
        batch.add_quad(p0, p1, p2, p3, col, bias=13.0)

    # Illuminated colorful storefront sign above awning
    batch.add_box(sx, 3.62, sz + 2.52, 5.6, 0.78, 0.24, sign_bg, emissive=True, bias=14.0)
    sign_blocks = (
        (-2.0, (255, 118, 128)),
        (-1.1, (255, 212, 92)),
        (-0.2, (92, 232, 198)),
        (0.7, (255, 162, 86)),
        (1.6, (124, 206, 255)),
    )
    for dx, col in sign_blocks:
        batch.add_box(sx + dx, 3.62, sz + 2.66, 0.66, 0.42, 0.08, col, emissive=True, bias=13.5)

    # Glowing outdoor soda cooler (right/+X) & cozy wooden bench (left/-X) on sidewalk
    batch.add_box(sx + 3.25, 0.85, sz + 2.85, 0.95, 1.65, 0.75, (218, 68, 72), bias=10.0)
    batch.add_box(sx + 3.25, 1.00, sz + 3.25, 0.72, 1.10, 0.08, (186, 238, 255), emissive=True, bias=9.5)
    batch.add_box(sx - 2.6, 0.48, sz + 2.95, 1.9, 0.12, 0.56, (152, 102, 66), bias=10.0)
    batch.add_box(sx - 2.6, 0.80, sz + 2.70, 1.9, 0.56, 0.10, (138, 92, 58), bias=10.5)
    batch.add_box(sx - 3.35, 0.24, sz + 2.95, 0.12, 0.44, 0.48, (82, 64, 54), bias=10.5)
    batch.add_box(sx - 1.85, 0.24, sz + 2.95, 0.12, 0.44, 0.48, (82, 64, 54), bias=10.5)

    # Warm golden additive window light spilling across sidewalk onto parked cyclist
    batch.add_light_poly(
        [
            (sx - 3.4, 2.45, sz + 2.50),
            (sx + 3.4, 2.45, sz + 2.50),
            (sx + 4.4, 0.06, z_inter - 3.1),
            (sx - 4.4, 0.06, z_inter - 3.1),
        ],
        (68, 52, 24),
    )


def append_t_intersection_world(
    batch: PolyBatch,
    timeline: RideTimeline,
    cam_pos: np.ndarray,
    t_sec: float,
    bass_pulse: float,
) -> None:
    """Stream the winding park path (+Z) meeting the infinite perpendicular road (-X..+X)."""
    z_inter = timeline.z_inter
    x_store = timeline.x_store
    z_path_end = z_inter - ROAD_HALF_W
    z_turn_entry = z_inter - LANE_OFFSET - TURN_RADIUS
    z_straight_start = max(10.0, z_turn_entry - 18.0)

    meadow_a = (62, 86, 68)
    meadow_b = (56, 78, 64)
    path_c = (132, 114, 96)
    road_c = (68, 72, 84)
    dash_c = (232, 198, 96)
    edge_c = (196, 200, 206)
    fence_c = (128, 98, 74)
    bush_c = (52, 92, 64)
    tree_trunk = (92, 68, 54)
    tree_leaf = (46, 84, 66)
    grass_c = (78, 116, 74)
    pole_c = (94, 100, 112)

    cam_x, _, cam_z = float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])

    # ------------------------------------------------------------------
    # A) Winding Park Path along +Z (visible whenever camera is near X=0 / approaching turn)
    # ------------------------------------------------------------------
    if cam_x < 42.0:
        step_z = 4.0
        z0_min = max(-8.0, math.floor((cam_z - 12.0) / step_z) * step_z)
        z0_max = min(z_path_end, cam_z + 82.0)
        z = z0_min
        seg_i = int(round(z / step_z))
        while z < z0_max:
            z_next = min(z_path_end, z + step_z)
            if z_next - z < 0.1:
                break
            cx0 = park_path_center_x(z, z_straight_start, z_turn_entry)
            cx1 = park_path_center_x(z_next, z_straight_start, z_turn_entry)
            g_col = meadow_a if seg_i % 2 == 0 else meadow_b

            # Meadow verges flanking park path
            batch.add_quad(
                batch.add_v(cx0 - 28.0, 0.0, z),
                batch.add_v(cx0 - PATH_HALF_W, 0.0, z),
                batch.add_v(cx1 - PATH_HALF_W, 0.0, z_next),
                batch.add_v(cx1 - 28.0, 0.0, z_next),
                g_col,
                bias=125.0,
            )
            batch.add_quad(
                batch.add_v(cx0 + PATH_HALF_W, 0.0, z),
                batch.add_v(cx0 + 28.0, 0.0, z),
                batch.add_v(cx1 + 28.0, 0.0, z_next),
                batch.add_v(cx1 + PATH_HALF_W, 0.0, z_next),
                g_col,
                bias=125.0,
            )

            # Park path surface flaring smoothly into the T-intersection apron
            flare0 = 1.6 * _smoothstep(z_path_end - 6.0, z_path_end, z)
            flare1 = 1.6 * _smoothstep(z_path_end - 6.0, z_path_end, z_next)
            batch.add_quad(
                batch.add_v(cx0 - PATH_HALF_W - flare0 * 0.4, 0.016, z),
                batch.add_v(cx0 + PATH_HALF_W + flare0 * 1.4, 0.016, z),
                batch.add_v(cx1 + PATH_HALF_W + flare1 * 1.4, 0.016, z_next),
                batch.add_v(cx1 - PATH_HALF_W - flare1 * 0.4, 0.016, z_next),
                path_c,
                bias=92.0,
            )

            # Park fences, swaying grass, bushes & trees stopping cleanly before T-junction apron
            if z_next < z_path_end - 4.0:
                h = (seg_i * 2654435761) & 0xFFFFFFFF
                sway = (0.10 + 0.06 * bass_pulse) * math.sin(t_sec * 1.8 + seg_i * 0.7)
                for side_i, side in enumerate((-1.0, 1.0)):
                    fx0 = cx0 + side * (PATH_HALF_W + 0.72)
                    fx1 = cx1 + side * (PATH_HALF_W + 0.72)
                    batch.add_tube((fx0, 0.0, z), (fx0, 0.88, z), 0.055, fence_c)
                    batch.add_tube((fx0, 0.72, z), (fx1, 0.72, z_next), 0.036, fence_c)
                    batch.add_tube((fx0, 0.36, z), (fx1, 0.36, z_next), 0.032, fence_c)

                    sub_h = (h >> (side_i * 7)) & 0xFF
                    gx = cx0 + side * (PATH_HALF_W + 1.15 + (sub_h % 5) * 0.16)
                    gz = z + 1.4
                    batch.add_tri(
                        batch.add_v(gx - 0.16, 0.0, gz),
                        batch.add_v(gx + 0.16, 0.0, gz),
                        batch.add_v(gx + sway, 0.55 + (sub_h % 3) * 0.12, gz + sway * 0.4),
                        grass_c,
                    )
                    if sub_h % 3 == 0:
                        bx_p = cx0 + side * (PATH_HALF_W + 1.85 + (sub_h % 4) * 0.35)
                        batch.add_cone(bx_p, 0.0, z + 2.0, 0.95, 0.72, 5, bush_c)
                    if (seg_i + side_i * 2) % 4 == 0 and z < z_path_end - 12.0:
                        tx = cx0 + side * (PATH_HALF_W + 3.4 + (sub_h % 5) * 0.85)
                        sc = 0.85 + (sub_h % 4) * 0.18
                        batch.add_tube((tx, 0.0, z + 1.0), (tx, 1.7 * sc, z + 1.0), 0.18 * sc, tree_trunk)
                        batch.add_cone(tx + sway * 0.5, 1.3 * sc, z + 1.0, 3.4 * sc, 1.25 * sc, 6, tree_leaf)
                        batch.add_cone(tx + sway * 0.9, 2.4 * sc, z + 1.0, 4.5 * sc, 0.92 * sc, 6, (54, 96, 74))

            z = z_next
            seg_i += 1

    # ------------------------------------------------------------------
    # B) Continuous Infinite Two-Lane Evening Road along X (-∞ .. +∞) at Z = z_inter
    #    Always rendered left AND right across the T-intersection so there is NEVER a dead end!
    # ------------------------------------------------------------------
    if (z_inter - cam_z) <= 88.0:
        step_x = 4.0
        # Stream generously in both -X and +X around camera X so perpendicular view is seamless
        x_min = math.floor((cam_x - 76.0) / step_x) * step_x
        x_max = math.ceil((cam_x + 84.0) / step_x) * step_x
        x = x_min
        seg_x = int(round(x / step_x))
        while x < x_max:
            x1 = x + step_x
            g_col = meadow_a if seg_x % 2 == 0 else meadow_b

            # North (+Z) ground meadow extending behind the perpendicular road
            batch.add_quad(
                batch.add_v(x, 0.0, z_inter + ROAD_HALF_W),
                batch.add_v(x1, 0.0, z_inter + ROAD_HALF_W),
                batch.add_v(x1, 0.0, z_inter + 32.0),
                batch.add_v(x, 0.0, z_inter + 32.0),
                g_col,
                bias=120.0,
            )
            # South (-Z) ground meadow (skip narrow path opening right around X in [-3, +6])
            if not -4.0 <= x <= 8.0:
                batch.add_quad(
                    batch.add_v(x, 0.0, z_inter - 32.0),
                    batch.add_v(x1, 0.0, z_inter - 32.0),
                    batch.add_v(x1, 0.0, z_inter - ROAD_HALF_W),
                    batch.add_v(x, 0.0, z_inter - ROAD_HALF_W),
                    g_col,
                    bias=120.0,
                )

            # Continuous two-lane evening asphalt road surface
            batch.add_quad(
                batch.add_v(x, 0.018, z_inter - ROAD_HALF_W),
                batch.add_v(x1, 0.018, z_inter - ROAD_HALF_W),
                batch.add_v(x1, 0.018, z_inter + ROAD_HALF_W),
                batch.add_v(x, 0.018, z_inter + ROAD_HALF_W),
                road_c,
                bias=88.0,
            )

            # Dashed golden-yellow center line along Z = z_inter
            if seg_x % 2 == 0:
                batch.add_quad(
                    batch.add_v(x + 0.6, 0.030, z_inter - 0.11),
                    batch.add_v(x1 - 0.6, 0.030, z_inter - 0.11),
                    batch.add_v(x1 - 0.6, 0.030, z_inter + 0.11),
                    batch.add_v(x + 0.6, 0.030, z_inter + 0.11),
                    dash_c,
                    bias=68.0,
                )

            # White shoulder edge lines (leave south shoulder open at T-intersection entrance)
            for side in (-1.0, 1.0):
                if side < 0.0 and (-3.0 <= x <= 7.0):
                    continue
                zs0 = z_inter + side * (ROAD_HALF_W - 0.24)
                zs1 = z_inter + side * (ROAD_HALF_W - 0.12)
                batch.add_quad(
                    batch.add_v(x, 0.028, zs0),
                    batch.add_v(x1, 0.028, zs0),
                    batch.add_v(x1, 0.028, zs1),
                    batch.add_v(x, 0.028, zs1),
                    edge_c,
                    bias=70.0,
                )

            near_store = abs(x - x_store) < 7.5
            near_junction = -5.0 <= x <= 9.0
            h = (seg_x * 2654435761) & 0xFFFFFFFF
            sway = (0.10 + 0.06 * bass_pulse) * math.sin(t_sec * 1.8 + seg_x * 0.7)

            for side_i, side in enumerate((-1.0, 1.0)):
                # Keep south (-1) side open at the park-path mouth & corner store apron
                if side < 0.0 and (near_junction or near_store):
                    continue
                fz = z_inter + side * (ROAD_HALF_W + 0.75)
                batch.add_tube((x, 0.0, fz), (x, 0.88, fz), 0.055, fence_c)
                batch.add_tube((x, 0.72, fz), (x1, 0.72, fz), 0.036, fence_c)
                batch.add_tube((x, 0.36, fz), (x1, 0.36, fz), 0.032, fence_c)

                sub_h = (h >> (side_i * 7)) & 0xFF
                gz = z_inter + side * (ROAD_HALF_W + 1.2 + (sub_h % 5) * 0.18)
                gx = x + 1.5
                batch.add_tri(
                    batch.add_v(gx, 0.0, gz - 0.16),
                    batch.add_v(gx, 0.0, gz + 0.16),
                    batch.add_v(gx + sway * 0.4, 0.55 + (sub_h % 3) * 0.12, gz + sway),
                    grass_c,
                )
                if sub_h % 3 == 0:
                    bz_p = z_inter + side * (ROAD_HALF_W + 1.9 + (sub_h % 4) * 0.35)
                    batch.add_cone(x + 2.0, 0.0, bz_p, 0.95, 0.72, 5, bush_c)
                if (seg_x + side_i * 2) % 4 == 0:
                    tz = z_inter + side * (ROAD_HALF_W + 3.6 + (sub_h % 5) * 0.85)
                    sc = 0.85 + (sub_h % 4) * 0.18
                    batch.add_tube((x + 1.0, 0.0, tz), (x + 1.0, 1.7 * sc, tz), 0.18 * sc, tree_trunk)
                    batch.add_cone(x + 1.0 + sway * 0.5, 1.3 * sc, tz, 3.4 * sc, 1.25 * sc, 6, tree_leaf)
                    batch.add_cone(x + 1.0 + sway * 0.9, 2.4 * sc, tz, 4.5 * sc, 0.92 * sc, 6, (54, 96, 74))

            # Warm glowing evening streetlamps alternating along north & south curbs
            if seg_x % 6 == 0 and not near_store:
                lamp_side = 1.0 if ((seg_x // 6) % 2 == 0 or near_junction) else -1.0
                lz = z_inter + lamp_side * (ROAD_HALF_W + 0.55)
                arm_z = z_inter + lamp_side * (ROAD_HALF_W - 0.85)
                batch.add_tube((x, 0.0, lz), (x, 4.6, lz), 0.08, pole_c)
                batch.add_tube((x, 4.55, lz), (x, 4.65, arm_z), 0.06, pole_c)
                batch.add_box(x, 4.52, arm_z, 0.24, 0.16, 0.36, (255, 224, 152), emissive=True)
                batch.add_light_poly(
                    [
                        (x, 4.46, arm_z - 0.20),
                        (x, 4.46, arm_z + 0.20),
                        (x + 1.8, 0.05, arm_z + 1.75),
                        (x - 1.8, 0.05, arm_z - 1.75),
                    ],
                    (44, 34, 16),
                )

            x = x1
            seg_x += 1

    # Render illuminated Corner Store whenever within view of x_store
    if abs(x_store - cam_x) <= 86.0 and abs(z_inter - cam_z) <= 86.0:
        append_corner_store(batch, x_store, z_inter)


# ---------------------------------------------------------------------------
# 480x360 Dusk 3D Software Renderer
# ---------------------------------------------------------------------------


class EveningBikeRenderer:
    """Vectorized 480x360 flat-shaded 3D dusk renderer with additive lighting & camera bank."""

    def __init__(self, pygame_mod, audio: RideAudioData, timeline: RideTimeline) -> None:
        self.pg = pygame_mod
        self.audio = audio
        self.timeline = timeline
        self.canvas = pygame_mod.Surface((NATIVE_W, NATIVE_H))
        self.light_surf = pygame_mod.Surface((NATIVE_W, NATIVE_H))
        rng = np.random.default_rng(1996)
        self.stars = [
            (int(rng.integers(10, NATIVE_W - 10)), int(rng.integers(8, 105)), int(rng.integers(160, 245)))
            for _ in range(38)
        ]

    def _sky_palette(self, t_sec: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
        cam_yaw: float,
    ) -> None:
        """Draw rich banded evening twilight sky, crescent moon, stars, & parallax hills."""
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
        self.pg.draw.rect(self.canvas, (54, 74, 62), (0, hor_y, NATIVE_W, NATIVE_H - hor_y))

        # Horizontal sky parallax tied smoothly to camera yaw (rotates naturally during 90° right turn!)
        yaw_shift = int(round(cam_yaw * 180.0))

        for idx, (sx, sy, br) in enumerate(self.stars):
            twinkle = 0.72 + 0.28 * math.sin(t_sec * 2.2 + idx * 1.7)
            val = int(br * twinkle)
            px = (sx - yaw_shift) % NATIVE_W
            self.canvas.set_at((px, sy), (val, val, min(255, val + 18)))

        moon_x = (365 - yaw_shift) % NATIVE_W
        moon_y = 56
        k_moon = (moon_y / float(hor_y)) / 0.55
        sky_at_moon = zenith * (1.0 - k_moon) + mid_sky * k_moon
        self.pg.draw.circle(self.canvas, (248, 240, 210), (moon_x, moon_y), 11)
        self.pg.draw.circle(
            self.canvas,
            (int(sky_at_moon[0]), int(sky_at_moon[1]), int(sky_at_moon[2])),
            (moon_x + 5, moon_y - 2),
            10,
        )

        # Distant twilight hillside silhouette scrolling with camera heading
        hill_col = (52, 48, 76)
        hill_pts = [(0, hor_y + 6)]
        for hx in range(0, NATIVE_W + 24, 24):
            phase = (hx + yaw_shift) * 0.018
            hy = hor_y - 12 - int(10 * math.sin(phase + 0.6) + 6 * math.cos(phase * 2.3))
            hill_pts.append((hx, hy))
        hill_pts.append((NATIVE_W, hor_y + 6))
        self.pg.draw.polygon(self.canvas, hill_col, hill_pts)

        if t_sec > 90.0:
            for i in range(18):
                lx = (i * 29 + 14 - yaw_shift) % NATIVE_W
                ly = hor_y - 4 - (i % 4) * 3
                glow = (255, 206, 130) if i % 3 != 0 else (188, 218, 255)
                self.pg.draw.rect(self.canvas, glow, (lx, ly, 2, 2))

    def _camera_for_frame(self, f: int) -> tuple[np.ndarray, np.ndarray]:
        """Smooth banking chase camera following the 90° right turn & orbiting at the store."""
        bx = float(self.timeline.bike_x[f])
        bz = float(self.timeline.bike_z[f])
        cyaw = float(self.timeline.cam_yaw[f])
        croll = float(self.timeline.cam_roll[f])
        orb = float(self.timeline.cam_orbit[f])
        t = f / float(FPS)

        # Local chase offset relative to smoothly tracked cam_yaw: slightly behind & left
        chase_off = np.array([-1.55 + 0.25 * math.sin(t * 0.25), 2.15, -4.45], dtype=np.float32)
        # Corner store close-up offset (left-rear 3/4 framing rider sipping + full glowing shop!)
        store_off = np.array([-5.15, 2.30, -2.55], dtype=np.float32)

        off = chase_off * (1.0 - orb) + store_off * orb
        cy, sy = math.cos(cyaw), math.sin(cyaw)
        cam_pos = np.array(
            [bx + off[0] * cy + off[2] * sy, off[1], bz - off[0] * sy + off[2] * cy],
            dtype=np.float32,
        )

        # Look ahead down the bike's path/road while riding; frame rider + full storefront at store
        target_chase = np.array([bx + 3.4 * sy, 1.32, bz + 3.4 * cy], dtype=np.float32)
        target_store = np.array(
            [bx + 0.65 * sy + 1.55 * cy, 1.95, bz + 0.65 * cy - 1.55 * sy],
            dtype=np.float32,
        )
        target = target_chase * (1.0 - orb) + target_store * orb

        fwd = target - cam_pos
        fwd /= float(np.linalg.norm(fwd))
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(up_w, fwd)
        right /= float(np.linalg.norm(right))
        up = np.cross(fwd, right)

        # Apply subtle camera roll/bank through the 90-degree right turn
        if abs(croll) > 1e-4:
            cr, sr = math.cos(croll), math.sin(croll)
            right_b = right * cr - up * sr
            up_b = right * sr + up * cr
            right, up = right_b, up_b

        rot = np.stack((right, up, fwd), axis=0).astype(np.float32)
        return cam_pos, rot

    def render_frame(self, frame_idx: int):
        """Render frame_idx onto the 480x360 Surface and return it."""
        f = max(0, min(self.audio.total_frames - 1, int(frame_idx)))
        t = f / float(FPS)

        zenith, mid_sky, horizon, fog_col = self._sky_palette(t)
        self._draw_twilight_sky(zenith, mid_sky, horizon, t, float(self.timeline.cam_yaw[f]))

        cam_pos, cam_rot = self._camera_for_frame(f)
        batch = PolyBatch()

        # 1) Park path + continuous perpendicular two-lane road + corner store
        append_t_intersection_world(batch, self.timeline, cam_pos, t, float(self.audio.bass_pulse[f]))

        # 2) Passing driverless car with right -> left -> right overtake & turn signals
        cx = float(self.timeline.car_x[f])
        cz = float(self.timeline.car_z[f])
        if not math.isnan(cx) and not math.isnan(cz):
            append_passing_car(
                batch,
                cx=cx,
                cz=cz,
                yaw=float(self.timeline.car_yaw[f]),
                wheel_ang=-t * 18.0,  # forward wheel spin
                turn_signal=int(self.timeline.car_signal[f]),
                t_sec=t,
            )

        # 3) Articulated low-poly cyclist & bike
        append_cyclist_and_bike(
            batch,
            bx=float(self.timeline.bike_x[f]),
            bz=float(self.timeline.bike_z[f]),
            yaw=float(self.timeline.bike_yaw[f]),
            roll=float(self.timeline.bike_roll[f]),
            crank_ang=float(self.timeline.crank_ang[f]),
            wheel_ang=float(self.timeline.wheel_ang[f]),
            foot_down=float(self.timeline.foot_down[f]),
            drink_phase=float(self.timeline.drink_phase[f]),
            bottle_in_hand=bool(self.timeline.bottle_in_hand[f]),
            t_sec=t,
        )

        # 4) Vectorized 3D projection, dusk shading, distance haze & painter's sort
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

        # 5) Additive light cones & glows pass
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
