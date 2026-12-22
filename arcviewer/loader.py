"""Offline beatmap (folder / .zip) loader."""

from __future__ import annotations

import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any, Optional

from .colors import Color, NullableColorPalette
from .models import (
    BeatmapBasicEvent,
    BeatmapBombNote,
    BeatmapBoostEvent,
    BeatmapBpmEvent,
    BeatmapBurstSlider,
    BeatmapColorNote,
    BeatmapCustomBasicEventData,
    BeatmapCustomObjectData,
    BeatmapDifficultyData,
    BeatmapInfo,
    BeatmapNjsEvent,
    BeatmapObstacle,
    BeatmapRotationEvent,
    BeatmapSlider,
    Bookmark,
    Difficulty,
    DifficultyCharacteristic,
    DifficultyRank,
    LoadedMap,
)

_VERSION_RX = re.compile(r'"?_?version"?\s*:\s*"([0-9]+(?:\.[0-9]+)*)"')

_V2_VALUE_TO_ROTATION = {
    0: -60.0,
    1: -45.0,
    2: -30.0,
    3: -15.0,
    4: 15.0,
    5: 30.0,
    6: 45.0,
    7: 60.0,
}


def _v2_color(obj: Optional[dict[str, Any]]) -> Optional[Color]:
    if not isinstance(obj, dict):
        return None
    return Color(
        float(obj.get("r", 0.0)),
        float(obj.get("g", 0.0)),
        float(obj.get("b", 0.0)),
        float(obj.get("a", 1.0) if obj.get("a") is not None else 1.0),
    )


def _transition_value(event_value: int) -> int:
    if event_value in (1, 2, 3, 4):
        return 4
    if event_value in (5, 6, 7, 8):
        return 8
    return 12


def _parse_custom_object_data(raw: Optional[dict[str, Any]], is_v2: bool = False) -> Optional[BeatmapCustomObjectData]:
    if not isinstance(raw, dict):
        return None
    coords = raw.get("_coordinates") if is_v2 else raw.get("coordinates", raw.get("_coordinates"))
    color = raw.get("_color") if is_v2 else raw.get("color", raw.get("_color"))
    njs = raw.get("_noteJumpMovementSpeed") if is_v2 else raw.get("noteJumpMovementSpeed", raw.get("_noteJumpMovementSpeed"))
    offset = raw.get("_noteJumpStartBeatOffset") if is_v2 else raw.get("noteJumpStartBeatOffset", raw.get("_noteJumpStartBeatOffset"))
    angle = raw.get("_cutDirection") if is_v2 else raw.get("angle", raw.get("_cutDirection"))
    size = raw.get("_scale") if is_v2 else raw.get("size", raw.get("_scale"))
    tail_coords = raw.get("_tailCoordinates") if is_v2 else raw.get("tailCoordinates", raw.get("_tailCoordinates"))
    return BeatmapCustomObjectData(
        coordinates=[float(v) for v in coords] if isinstance(coords, list) else None,
        color=[float(v) for v in color] if isinstance(color, list) else None,
        note_jump_movement_speed=float(njs) if njs is not None else None,
        note_jump_start_beat_offset=float(offset) if offset is not None else None,
        angle=float(angle) if angle is not None else None,
        size=[float(v) for v in size] if isinstance(size, list) else None,
        tail_coordinates=[float(v) for v in tail_coords] if isinstance(tail_coords, list) else None,
    )


def _parse_custom_basic_event(raw: Optional[dict[str, Any]], is_v2: bool = False) -> Optional[BeatmapCustomBasicEventData]:
    if not isinstance(raw, dict):
        return None
    light_id_raw = raw.get("_lightID") if is_v2 else raw.get("lightID", raw.get("_lightID"))
    if isinstance(light_id_raw, int):
        light_id = [light_id_raw]
    elif isinstance(light_id_raw, list):
        light_id = [int(v) for v in light_id_raw]
    else:
        light_id = None

    color_raw = raw.get("_color") if is_v2 else raw.get("color", raw.get("_color"))
    lock_rot_raw = raw.get("_lockPosition") if is_v2 else raw.get("lockRotation", raw.get("_lockPosition"))
    if isinstance(lock_rot_raw, str):
        lock_rotation = lock_rot_raw.lower() == "true"
    else:
        lock_rotation = bool(lock_rot_raw) if lock_rot_raw is not None else False

    speed = raw.get("_speed") if is_v2 else raw.get("speed", raw.get("_speed"))
    direction = raw.get("_direction") if is_v2 else raw.get("direction", raw.get("_direction"))
    rotation = raw.get("_rotation") if is_v2 else raw.get("rotation", raw.get("_rotation"))
    step = raw.get("_step") if is_v2 else raw.get("step", raw.get("_step"))
    prop = raw.get("_prop") if is_v2 else raw.get("prop", raw.get("_prop"))

    return BeatmapCustomBasicEventData(
        light_id=light_id,
        color=[float(v) for v in color_raw] if isinstance(color_raw, list) else None,
        easing=raw.get("_easing") if is_v2 else raw.get("easing", raw.get("_easing")),
        lerp_type=raw.get("_lerpType") if is_v2 else raw.get("lerpType", raw.get("_lerpType")),
        lock_rotation=lock_rotation,
        name_filter=raw.get("_nameFilter") if is_v2 else raw.get("nameFilter", raw.get("_nameFilter")),
        rotation=float(rotation) if rotation is not None else None,
        step=float(step) if step is not None else None,
        prop=float(prop) if prop is not None else None,
        speed=float(speed) if speed is not None else None,
        direction=int(direction) if direction is not None else None,
    )


def _extract_version(text: str) -> str:
    m = _VERSION_RX.search(text[:512])
    return m.group(1) if m else ""


def _parse_info_v4(data: dict[str, Any]) -> tuple[BeatmapInfo, list[dict[str, Any]]]:
    song = data.get("song") or {}
    audio = data.get("audio") or {}
    env_names = list(data.get("environmentNames") or ["DefaultEnvironment"])
    if not env_names:
        env_names = ["DefaultEnvironment"]

    schemes: list[NullableColorPalette] = []
    for s in data.get("colorSchemes") or []:
        use_override = bool(s.get("useOverride", False))
        override_notes = bool(s.get("overrideNotes", False))
        override_lights = bool(s.get("overrideLights", False))
        if not use_override and not override_notes and not override_lights:
            schemes.append(NullableColorPalette())
            continue
        schemes.append(
            NullableColorPalette(
                left_note=Color.from_hex(s.get("saberAColor")) if override_notes else None,
                right_note=Color.from_hex(s.get("saberBColor")) if override_notes else None,
                wall=Color.from_hex(s.get("obstaclesColor")) if override_notes else None,
                light_1=Color.from_hex(s.get("environmentColor0")) if override_lights else None,
                light_2=Color.from_hex(s.get("environmentColor1")) if override_lights else None,
                white_light=Color(1.0, 1.0, 1.0) if override_lights else None,
                boost_light_1=Color.from_hex(s.get("environmentColor0Boost") or s.get("environmentColor1")) if override_lights else None,
                boost_light_2=Color.from_hex(s.get("environmentColor1Boost")) if override_lights else None,
                boost_white_light=Color(1.0, 1.0, 1.0) if override_lights else None,
            )
        )

    info = BeatmapInfo(
        version=str(data.get("version", "4.0.0")),
        title=str(song.get("title", "")),
        sub_title=str(song.get("subTitle", "")),
        author=str(song.get("author", "")),
        song_filename=str(audio.get("songFilename", "")),
        song_duration=float(audio.get("songDuration", 0.0) or 0.0),
        audio_data_filename=str(audio.get("audioDataFilename", "")),
        bpm=max(0.0001, float(audio.get("bpm", 120.0) or 120.0)),
        cover_image_filename=str(data.get("coverImageFilename", "")),
        environment_names=env_names,
        color_schemes=schemes,
        use_audio_metadata=True,
    )
    diff_entries = list(data.get("difficultyBeatmaps") or [])
    return info, diff_entries


def _parse_info_v2(data: dict[str, Any]) -> tuple[BeatmapInfo, list[dict[str, Any]]]:
    env_name = str(data.get("_environmentName") or "DefaultEnvironment")
    all_dir_env = str(data.get("_allDirectionsEnvironmentName") or "GlassDesertEnvironment")
    env_names = list(data.get("_environmentNames") or [])
    if env_name not in env_names:
        env_names.append(env_name)
    if all_dir_env not in env_names:
        env_names.append(all_dir_env)

    schemes: list[NullableColorPalette] = []
    for container in data.get("_colorSchemes") or []:
        if not container.get("useOverride"):
            schemes.append(NullableColorPalette())
            continue
        cs = container.get("colorScheme") or {}
        schemes.append(
            NullableColorPalette(
                left_note=_v2_color(cs.get("saberAColor")),
                right_note=_v2_color(cs.get("saberBColor")),
                light_1=_v2_color(cs.get("environmentColor0")),
                light_2=_v2_color(cs.get("environmentColor1")),
                white_light=Color(1.0, 1.0, 1.0),
                boost_light_1=_v2_color(cs.get("environmentColor0Boost")),
                boost_light_2=_v2_color(cs.get("environmentColor1Boost")),
                boost_white_light=Color(1.0, 1.0, 1.0),
                wall=_v2_color(cs.get("obstaclesColor")),
            )
        )

    level_author = str(data.get("_levelAuthorName") or "")
    mappers = [level_author] if level_author else []
    diff_entries: list[dict[str, Any]] = []
    orig_env_list = list(data.get("_environmentNames") or [])

    for bset in data.get("_difficultyBeatmapSets") or []:
        char_name = str(bset.get("_beatmapCharacteristicName") or "Standard")
        char_enum = DifficultyCharacteristic.from_string(char_name)
        for d in bset.get("_difficultyBeatmaps") or []:
            env_idx_v2 = int(d.get("_environmentNameIdx", 0) or 0)
            if 0 < env_idx_v2 < len(orig_env_list):
                chosen_env = orig_env_list[env_idx_v2]
            else:
                is_all_dir = char_enum in (DifficultyCharacteristic.ThreeSixty, DifficultyCharacteristic.Ninety)
                chosen_env = all_dir_env if is_all_dir else env_name
            env_idx = env_names.index(chosen_env)

            v2_custom = d.get("_customData") or {}
            v4_custom = {
                "difficultyLabel": v2_custom.get("_difficultyLabel"),
                "requirements": v2_custom.get("_requirements") or [],
                "oneSaber": v2_custom.get("_oneSaber"),
                "songCoreColors": NullableColorPalette(
                    left_note=_v2_color(v2_custom.get("_colorLeft")),
                    right_note=_v2_color(v2_custom.get("_colorRight")),
                    light_1=_v2_color(v2_custom.get("_envColorLeft")),
                    light_2=_v2_color(v2_custom.get("_envColorRight")),
                    white_light=_v2_color(v2_custom.get("_envColorWhite")),
                    boost_light_1=_v2_color(v2_custom.get("_envColorLeftBoost")),
                    boost_light_2=_v2_color(v2_custom.get("_envColorRightBoost")),
                    boost_white_light=_v2_color(v2_custom.get("_envColorWhiteBoost")),
                    wall=_v2_color(v2_custom.get("_obstacleColor")),
                ),
            }
            diff_entries.append(
                {
                    "characteristic": char_name,
                    "difficulty": str(d.get("_difficulty", "ExpertPlus")),
                    "beatmapAuthors": {"mappers": mappers, "lighters": []},
                    "environmentNameIdx": env_idx,
                    "beatmapColorSchemeIdx": int(d.get("_beatmapColorSchemeIdx", 0) or 0),
                    "noteJumpMovementSpeed": float(d.get("_noteJumpMovementSpeed", 0.0) or 0.0),
                    "noteJumpStartBeatOffset": float(d.get("_noteJumpStartBeatOffset", 0.0) or 0.0),
                    "beatmapDataFilename": str(d.get("_beatmapFilename", "")),
                    "lightshowDataFilename": "",
                    "customData": v4_custom,
                }
            )

    offset = data.get("_songTimeOffset")
    info = BeatmapInfo(
        version=str(data.get("_version", "2.1.0")),
        title=str(data.get("_songName", "")),
        sub_title=str(data.get("_songSubName", "")),
        author=str(data.get("_songAuthorName", "")),
        song_filename=str(data.get("_songFilename", "")),
        bpm=max(0.0001, float(data.get("_beatsPerMinute", 120.0) or 120.0)),
        cover_image_filename=str(data.get("_coverImageFilename", "")),
        environment_names=env_names,
        color_schemes=schemes,
        song_time_offset=float(offset) if offset is not None and abs(float(offset)) > 1e-5 else None,
        use_audio_metadata=False,
    )
    return info, diff_entries


def _parse_audio_data_v4(raw: dict[str, Any]) -> list[BeatmapBpmEvent]:
    freq = int(raw.get("songFrequency", 0) or 0)
    bpm_data = raw.get("bpmData") or []
    if freq <= 0 or not bpm_data:
        return []
    events: list[BeatmapBpmEvent] = []
    for region in bpm_data:
        dur = float(region.get("ei", 0) - region.get("si", 0)) / float(freq)
        beats = float(region.get("eb", 0.0)) - float(region.get("sb", 0.0))
        if dur > 0:
            events.append(BeatmapBpmEvent(b=float(region.get("sb", 0.0)), m=beats / (dur / 60.0)))
    return events


def _parse_difficulty_v2(raw: dict[str, Any]) -> BeatmapDifficultyData:
    notes: list[BeatmapColorNote] = []
    bombs: list[BeatmapBombNote] = []
    for n in raw.get("_notes") or []:
        cd_raw = n.get("_customData")
        if isinstance(cd_raw, dict) and cd_raw.get("_fake"):
            continue
        ntype = int(n.get("_type", 0))
        cd = _parse_custom_object_data(cd_raw, is_v2=True)
        if ntype in (0, 1):
            cut_dir = int(n.get("_cutDirection", 0))
            if cd is not None and cd.angle is not None and cut_dir != 8:
                cut_dir = 1
            notes.append(
                BeatmapColorNote(
                    b=float(n.get("_time", 0.0)),
                    x=int(n.get("_lineIndex", 0)),
                    y=int(n.get("_lineLayer", 0)),
                    c=ntype,
                    d=cut_dir,
                    a=0,
                    custom_data=cd,
                )
            )
        elif ntype == 3:
            bombs.append(
                BeatmapBombNote(
                    b=float(n.get("_time", 0.0)),
                    x=int(n.get("_lineIndex", 0)),
                    y=int(n.get("_lineLayer", 0)),
                    custom_data=cd,
                )
            )

    walls: list[BeatmapObstacle] = []
    for o in raw.get("_obstacles") or []:
        cd_raw = o.get("_customData")
        if isinstance(cd_raw, dict) and cd_raw.get("_fake"):
            continue
        otype = int(o.get("_type", 0))
        wall_y = 0 if otype == 0 else 2
        wall_h = 5 if otype == 0 else 3
        if otype >= 1000:
            if otype > 4000:
                t = otype - 4001
                pos = t % 1000
                height = (t - pos) // 1000
                wall_y = (pos * 5) + 1000
                wall_h = (height * 5) + 1000
            else:
                height = otype - 1000
                wall_h = (height * 5) + 1000
                wall_y = 0
        walls.append(
            BeatmapObstacle(
                b=float(o.get("_time", 0.0)),
                x=int(o.get("_lineIndex", 0)),
                y=wall_y,
                d=float(o.get("_duration", 0.0)),
                w=int(o.get("_width", 1)),
                h=wall_h,
                custom_data=_parse_custom_object_data(cd_raw, is_v2=True),
            )
        )

    arcs: list[BeatmapSlider] = []
    for s in raw.get("_sliders") or []:
        arcs.append(
            BeatmapSlider(
                b=float(s.get("_headTime", 0.0)),
                c=int(s.get("_colorType", 0)),
                x=int(s.get("_headLineIndex", 0)),
                y=int(s.get("_headLineLayer", 0)),
                d=int(s.get("_headCutDirection", 0)),
                mu=float(s.get("_headControlPointLengthMultiplier", 1.0)),
                tb=float(s.get("_tailTime", 0.0)),
                tx=int(s.get("_tailLineIndex", 0)),
                ty=int(s.get("_tailLineLayer", 0)),
                tc=int(s.get("_tailCutDirection", 0)),
                tmu=float(s.get("_tailControlPointLengthMultiplier", 1.0)),
                m=int(s.get("_sliderMidAnchorMode", 0)),
            )
        )

    rot_events: list[BeatmapRotationEvent] = []
    basic_events: list[BeatmapBasicEvent] = []
    boost_events: list[BeatmapBoostEvent] = []
    bpm_events: list[BeatmapBpmEvent] = []

    for e in raw.get("_events") or []:
        et = int(e.get("_type", 0))
        val = int(e.get("_value", 0))
        t = float(e.get("_time", 0.0))
        fval = e.get("_floatValue")
        cd_raw = e.get("_customData")
        if et in (14, 15):
            rot = cd_raw.get("_rotation") if isinstance(cd_raw, dict) else None
            if rot is None:
                rot = _V2_VALUE_TO_ROTATION.get(max(0, min(7, val)), 0.0)
            rot_events.append(BeatmapRotationEvent(b=t, e=float(et - 14), r=float(rot)))
        elif et == 5:
            boost_events.append(BeatmapBoostEvent(b=t, o=val > 0))
        elif et == 100:
            if fval is not None:
                bpm_events.append(BeatmapBpmEvent(b=t, m=float(fval)))
        else:
            cd = _parse_custom_basic_event(cd_raw, is_v2=True)
            new_ev = BeatmapBasicEvent(
                b=t,
                et=et,
                i=val,
                f=float(fval) if fval is not None else 1.0,
                custom_data=cd,
            )
            grad = cd_raw.get("_lightGradient") if isinstance(cd_raw, dict) else None
            if isinstance(grad, dict) and cd is not None:
                end_b = t + float(grad.get("_duration", 0.0))
                cd.color = [float(v) for v in (grad.get("_startColor") or [])] or cd.color
                cd.easing = grad.get("_easing") or cd.easing
                basic_events.append(new_ev)
                basic_events.append(
                    BeatmapBasicEvent(
                        b=end_b,
                        et=et,
                        i=_transition_value(val),
                        f=float(fval) if fval is not None else 1.0,
                        custom_data=BeatmapCustomBasicEventData(
                            color=[float(v) for v in (grad.get("_endColor") or [])] or None,
                            light_id=cd.light_id,
                        ),
                    )
                )
            else:
                basic_events.append(new_ev)

    bookmarks: list[Bookmark] = []
    cd_diff = raw.get("_customData") or {}
    for bm in cd_diff.get("_bookmarks") or []:
        c_arr = bm.get("_color")
        color = Color(c_arr[0], c_arr[1], c_arr[2]) if isinstance(c_arr, list) and len(c_arr) >= 3 else Color(1.0, 1.0, 1.0)
        bookmarks.append(Bookmark(beat=float(bm.get("_time", 0.0)), label=str(bm.get("_name", "")), color=color))

    return BeatmapDifficultyData(
        version=str(raw.get("_version", "2.6.0")),
        bpm_events=bpm_events,
        rotation_events=rot_events,
        notes=notes,
        bombs=bombs,
        walls=walls,
        arcs=arcs,
        chains=[],
        basic_events=basic_events,
        boost_events=boost_events,
        bookmarks=bookmarks,
    )


def _parse_difficulty_v3(raw: dict[str, Any]) -> BeatmapDifficultyData:
    bpm_events = [BeatmapBpmEvent(b=float(e.get("b", 0.0)), m=float(e.get("m", 120.0))) for e in (raw.get("bpmEvents") or [])]
    rot_events = [BeatmapRotationEvent(b=float(e.get("b", 0.0)), e=float(e.get("e", 0.0)), r=float(e.get("r", 0.0))) for e in (raw.get("rotationEvents") or [])]

    notes = [
        BeatmapColorNote(
            b=float(n.get("b", 0.0)),
            x=int(n.get("x", 0)),
            y=int(n.get("y", 0)),
            c=int(n.get("c", 0)),
            d=int(n.get("d", 0)),
            a=int(n.get("a", 0)),
            custom_data=_parse_custom_object_data(n.get("customData")),
        )
        for n in (raw.get("colorNotes") or [])
    ]
    bombs = [
        BeatmapBombNote(
            b=float(n.get("b", 0.0)),
            x=int(n.get("x", 0)),
            y=int(n.get("y", 0)),
            custom_data=_parse_custom_object_data(n.get("customData")),
        )
        for n in (raw.get("bombNotes") or [])
    ]
    walls = [
        BeatmapObstacle(
            b=float(o.get("b", 0.0)),
            x=int(o.get("x", 0)),
            y=int(o.get("y", 0)),
            d=float(o.get("d", 0.0)),
            w=int(o.get("w", 1)),
            h=int(o.get("h", 1)),
            custom_data=_parse_custom_object_data(o.get("customData")),
        )
        for o in (raw.get("obstacles") or [])
    ]
    arcs = [
        BeatmapSlider(
            b=float(s.get("b", 0.0)),
            x=int(s.get("x", 0)),
            y=int(s.get("y", 0)),
            c=int(s.get("c", 0)),
            d=int(s.get("d", 0)),
            mu=float(s.get("mu", 1.0)),
            tb=float(s.get("tb", 0.0)),
            tx=int(s.get("tx", 0)),
            ty=int(s.get("ty", 0)),
            tc=int(s.get("tc", 0)),
            tmu=float(s.get("tmu", 1.0)),
            m=int(s.get("m", 0)),
            custom_data=_parse_custom_object_data(s.get("customData")),
        )
        for s in (raw.get("sliders") or [])
    ]
    chains = [
        BeatmapBurstSlider(
            b=float(c.get("b", 0.0)),
            x=int(c.get("x", 0)),
            y=int(c.get("y", 0)),
            c=int(c.get("c", 0)),
            d=int(c.get("d", 0)),
            tb=float(c.get("tb", 0.0)),
            tx=int(c.get("tx", 0)),
            ty=int(c.get("ty", 0)),
            sc=int(c.get("sc", 1)),
            s=float(c.get("s", 1.0)),
            custom_data=_parse_custom_object_data(c.get("customData")),
        )
        for c in (raw.get("burstSliders") or [])
    ]
    basic_events = [
        BeatmapBasicEvent(
            b=float(e.get("b", 0.0)),
            et=int(e.get("et", 0)),
            i=int(e.get("i", 0)),
            f=float(e.get("f", 1.0)),
            custom_data=_parse_custom_basic_event(e.get("customData")),
        )
        for e in (raw.get("basicBeatmapEvents") or raw.get("basicBeatMapEvents") or [])
    ]
    boost_events = [
        BeatmapBoostEvent(b=float(e.get("b", 0.0)), o=bool(e.get("o", False)))
        for e in (raw.get("colorBoostBeatmapEvents") or raw.get("colorBoostBeatMapEvents") or [])
    ]

    bookmarks: list[Bookmark] = []
    cd = raw.get("customData") or {}
    for bm in cd.get("bookmarks") or []:
        c_arr = bm.get("c")
        color = Color(c_arr[0], c_arr[1], c_arr[2]) if isinstance(c_arr, list) and len(c_arr) >= 3 else Color(1.0, 1.0, 1.0)
        bookmarks.append(Bookmark(beat=float(bm.get("b", 0.0)), label=str(bm.get("n", "")), color=color))

    return BeatmapDifficultyData(
        version=str(raw.get("version", "3.3.0")),
        bpm_events=bpm_events,
        rotation_events=rot_events,
        notes=notes,
        bombs=bombs,
        walls=walls,
        arcs=arcs,
        chains=chains,
        basic_events=basic_events,
        boost_events=boost_events,
        bookmarks=bookmarks,
    )


def _get_idx(arr: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    if 0 <= idx < len(arr):
        return arr[idx]
    return {}


def _parse_difficulty_v4(raw: dict[str, Any], lightshow: Optional[dict[str, Any]], bpm_events: list[BeatmapBpmEvent]) -> BeatmapDifficultyData:
    notes_data = raw.get("colorNotesData") or []
    bombs_data = raw.get("bombNotesData") or []
    walls_data = raw.get("obstaclesData") or []
    arcs_data = raw.get("arcsData") or []
    chains_data = raw.get("chainsData") or []
    rot_data = raw.get("spawnRotationsData") or []
    njs_data = raw.get("njsEventData") or []

    notes: list[BeatmapColorNote] = []
    for el in raw.get("colorNotes") or []:
        d = _get_idx(notes_data, int(el.get("i", 0)))
        notes.append(
            BeatmapColorNote(
                b=float(el.get("b", 0.0)),
                x=int(d.get("x", 0)),
                y=int(d.get("y", 0)),
                c=int(d.get("c", 0)),
                d=int(d.get("d", 0)),
                a=int(d.get("a", 0)),
            )
        )

    bombs: list[BeatmapBombNote] = []
    for el in raw.get("bombNotes") or []:
        d = _get_idx(bombs_data, int(el.get("i", 0)))
        bombs.append(BeatmapBombNote(b=float(el.get("b", 0.0)), x=int(d.get("x", 0)), y=int(d.get("y", 0))))

    walls: list[BeatmapObstacle] = []
    for el in raw.get("obstacles") or []:
        d = _get_idx(walls_data, int(el.get("i", 0)))
        walls.append(
            BeatmapObstacle(
                b=float(el.get("b", 0.0)),
                x=int(d.get("x", 0)),
                y=int(d.get("y", 0)),
                d=float(d.get("d", 0.0)),
                w=int(d.get("w", 1)),
                h=int(d.get("h", 1)),
            )
        )

    arcs: list[BeatmapSlider] = []
    for el in raw.get("arcs") or []:
        hd = _get_idx(notes_data, int(el.get("hi", 0)))
        td = _get_idx(notes_data, int(el.get("ti", 0)))
        ad = _get_idx(arcs_data, int(el.get("ai", 0)))
        arcs.append(
            BeatmapSlider(
                b=float(el.get("hb", 0.0)),
                x=int(hd.get("x", 0)),
                y=int(hd.get("y", 0)),
                c=int(hd.get("c", 0)),
                d=int(hd.get("d", 0)),
                mu=float(ad.get("m", 1.0)),
                tb=float(el.get("tb", 0.0)),
                tx=int(td.get("x", 0)),
                ty=int(td.get("y", 0)),
                tc=int(td.get("d", 0)),
                tmu=float(ad.get("tm", 1.0)),
                m=int(ad.get("a", 0)),
            )
        )

    chains: list[BeatmapBurstSlider] = []
    for el in raw.get("chains") or []:
        hd = _get_idx(notes_data, int(el.get("i", 0)))
        cd = _get_idx(chains_data, int(el.get("ci", 0)))
        chains.append(
            BeatmapBurstSlider(
                b=float(el.get("hb", 0.0)),
                x=int(hd.get("x", 0)),
                y=int(hd.get("y", 0)),
                c=int(hd.get("c", 0)),
                d=int(hd.get("d", 0)),
                tb=float(el.get("tb", 0.0)),
                tx=int(cd.get("tx", 0)),
                ty=int(cd.get("ty", 0)),
                sc=int(cd.get("c", 1)),
                s=float(cd.get("s", 1.0)),
            )
        )

    rot_events: list[BeatmapRotationEvent] = []
    for el in raw.get("spawnRotations") or []:
        d = _get_idx(rot_data, int(el.get("i", 0)))
        rot_events.append(BeatmapRotationEvent(b=float(el.get("b", 0.0)), e=float(d.get("t", 0.0)), r=float(d.get("r", 0.0))))

    njs_events: list[BeatmapNjsEvent] = []
    for el in raw.get("njsEvents") or []:
        d = _get_idx(njs_data, int(el.get("i", 0)))
        njs_events.append(
            BeatmapNjsEvent(
                b=float(el.get("b", 0.0)),
                p=int(d.get("p", 0)),
                e=int(d.get("e", 0)),
                d=float(d.get("d", 0.0)),
            )
        )

    basic_events: list[BeatmapBasicEvent] = []
    boost_events: list[BeatmapBoostEvent] = []
    if isinstance(lightshow, dict):
        b_data = lightshow.get("basicEventsData") or []
        for el in lightshow.get("basicEvents") or []:
            d = _get_idx(b_data, int(el.get("i", 0)))
            basic_events.append(
                BeatmapBasicEvent(
                    b=float(el.get("b", 0.0)),
                    et=int(d.get("t", 0)),
                    i=int(d.get("i", 0)),
                    f=float(d.get("f", 1.0)),
                )
            )
        boost_data = lightshow.get("colorBoostEventsData") or []
        for el in lightshow.get("colorBoostEvents") or []:
            d = _get_idx(boost_data, int(el.get("i", 0)))
            boost_events.append(BeatmapBoostEvent(b=float(el.get("b", 0.0)), o=bool(d.get("b", False))))

    return BeatmapDifficultyData(
        version=str(raw.get("version", "4.0.0")),
        bpm_events=list(bpm_events),
        rotation_events=rot_events,
        notes=notes,
        bombs=bombs,
        walls=walls,
        arcs=arcs,
        chains=chains,
        njs_events=njs_events,
        basic_events=basic_events,
        boost_events=boost_events,
    )


def _parse_difficulty_json(
    text: str,
    lightshow: Optional[dict[str, Any]],
    bpm_events: list[BeatmapBpmEvent],
) -> BeatmapDifficultyData:
    raw = json.loads(text)
    version = _extract_version(text) or str(raw.get("version") or raw.get("_version") or "")
    if version.startswith("4.") or "colorNotesData" in raw:
        return _parse_difficulty_v4(raw, lightshow, bpm_events)
    if version.startswith("3.") or "colorNotes" in raw or "basicBeatmapEvents" in raw or "basicBeatMapEvents" in raw:
        return _parse_difficulty_v3(raw)
    if version.startswith("2.") or "_notes" in raw:
        return _parse_difficulty_v2(raw)
    return BeatmapDifficultyData()


class _MapSource:
    """Case-insensitive file accessor for a local directory or .zip archive."""

    def __init__(self, path: Path):
        self.path = path
        self.zip_file: Optional[zipfile.ZipFile] = None
        self.entries: dict[str, str] = {}
        self.prefix = ""

        if path.is_file() and path.suffix.lower() == ".zip":
            self.zip_file = zipfile.ZipFile(path, "r")
            for name in self.zip_file.namelist():
                if not name.endswith("/"):
                    norm = name.replace("\\", "/").lstrip("./")
                    self.entries[norm.lower()] = name
            # Support zips that wrap the map in a single top-level folder
            if "info.dat" not in self.entries:
                for low in self.entries:
                    if low.endswith("/info.dat"):
                        self.prefix = low[: -len("info.dat")]
                        break
        elif path.is_dir():
            for root, _, files in os.walk(path):
                rel_root = os.path.relpath(root, path)
                for fn in files:
                    rel = fn if rel_root == "." else f"{rel_root}/{fn}"
                    norm = rel.replace("\\", "/")
                    self.entries[norm.lower()] = str(Path(root) / fn)
        else:
            raise FileNotFoundError(f"Map path not found: {path}")

    def read_bytes(self, rel_path: str) -> Optional[bytes]:
        if not rel_path:
            return None
        norm = rel_path.replace("\\", "/").lstrip("./").lower()
        key = self.prefix + norm if (self.prefix and (self.prefix + norm) in self.entries) else norm
        target = self.entries.get(key)
        if target is None:
            return None
        if self.zip_file is not None:
            return self.zip_file.read(target)
        return Path(target).read_bytes()

    def read_text(self, rel_path: str) -> Optional[str]:
        data = self.read_bytes(rel_path)
        if data is None:
            return None
        return data.decode("utf-8-sig", errors="replace")

    def list_bookmark_files(self) -> list[str]:
        res = []
        prefix_bm = self.prefix + "bookmarks/"
        for low in self.entries:
            if (low.startswith(prefix_bm) or low.startswith("bookmarks/")) and low.endswith(".bookmarks.dat"):
                res.append(low[len(self.prefix) :] if self.prefix and low.startswith(self.prefix) else low)
        return res

    def close(self) -> None:
        if self.zip_file is not None:
            self.zip_file.close()
            self.zip_file = None


def load_map(path: str | Path) -> LoadedMap:
    """Load a Beat Saber map from a local directory or .zip file."""
    src = _MapSource(Path(path))
    try:
        info_text = src.read_text("Info.dat")
        if not info_text:
            raise ValueError("Info.dat not found or empty in map folder/zip.")

        info_raw = json.loads(info_text)
        version = _extract_version(info_text) or str(info_raw.get("version") or info_raw.get("_version") or "")
        if version.startswith("4.") or ("song" in info_raw and "difficultyBeatmaps" in info_raw):
            info, diff_entries = _parse_info_v4(info_raw)
        elif version.startswith("2.") or "_songName" in info_raw or "_difficultyBeatmapSets" in info_raw:
            info, diff_entries = _parse_info_v2(info_raw)
        else:
            raise ValueError(f"Unsupported Info.dat format/version: {version!r}")

        bpm_events: list[BeatmapBpmEvent] = []
        if info.use_audio_metadata and info.audio_data_filename:
            ad_text = src.read_text(info.audio_data_filename)
            if ad_text:
                bpm_events = _parse_audio_data_v4(json.loads(ad_text))

        lightshow_cache: dict[str, dict[str, Any]] = {}
        difficulties: list[Difficulty] = []

        for entry in diff_entries:
            diff_file = entry.get("beatmapDataFilename", "")
            diff_text = src.read_text(diff_file)
            if not diff_text:
                continue

            ls_file = entry.get("lightshowDataFilename", "")
            ls_data = None
            if ls_file:
                if ls_file not in lightshow_cache:
                    ls_text = src.read_text(ls_file)
                    if ls_text:
                        lightshow_cache[ls_file] = json.loads(ls_text)
                ls_data = lightshow_cache.get(ls_file)

            bm_diff = _parse_difficulty_json(diff_text, ls_data, bpm_events)

            char_enum = DifficultyCharacteristic.from_string(entry.get("characteristic", "Standard"))
            rank_enum = DifficultyRank.from_string(entry.get("difficulty", "ExpertPlus"))
            env_idx = int(entry.get("environmentNameIdx", 0) or 0)
            env_name = info.environment_names[env_idx] if 0 <= env_idx < len(info.environment_names) else info.environment_names[0]

            cs_idx = int(entry.get("beatmapColorSchemeIdx", 0) or 0)
            color_scheme = info.color_schemes[cs_idx] if 0 <= cs_idx < len(info.color_schemes) else None

            authors = entry.get("beatmapAuthors") or {}
            custom = entry.get("customData") or {}
            song_core_colors = custom.get("songCoreColors")
            if song_core_colors is None and isinstance(custom, dict):
                cl = _v2_color(custom.get("_colorLeft")) or Color.from_hex(custom.get("colorLeft")) or _v2_color(custom.get("colorLeft") if isinstance(custom.get("colorLeft"), dict) else None)
                cr = _v2_color(custom.get("_colorRight")) or Color.from_hex(custom.get("colorRight")) or _v2_color(custom.get("colorRight") if isinstance(custom.get("colorRight"), dict) else None)
                cw = _v2_color(custom.get("_obstacleColor")) or Color.from_hex(custom.get("obstacleColor"))
                if cl or cr or cw:
                    song_core_colors = NullableColorPalette(left_note=cl, right_note=cr, wall=cw)

            difficulties.append(
                Difficulty(
                    characteristic=char_enum,
                    difficulty_rank=rank_enum,
                    beatmap_difficulty=bm_diff,
                    note_jump_speed=float(entry.get("noteJumpMovementSpeed", 0.0) or 0.0),
                    spawn_offset=float(entry.get("noteJumpStartBeatOffset", 0.0) or 0.0),
                    environment_name=env_name,
                    color_scheme=color_scheme,
                    song_core_colors=song_core_colors,
                    mappers=list(authors.get("mappers") or []),
                    lighters=list(authors.get("lighters") or []),
                    label=str(custom.get("difficultyLabel") or rank_enum.default_label),
                    requirements=list(custom.get("requirements") or []),
                    force_one_saber=bool(custom.get("oneSaber") or False),
                )
            )

        if not difficulties:
            raise ValueError("No valid difficulties could be loaded.")

        # Official Bookmarks/*.bookmarks.dat
        for bm_rel in src.list_bookmark_files():
            bm_text = src.read_text(bm_rel)
            if not bm_text:
                continue
            try:
                bm_raw = json.loads(bm_text)
                t_char = DifficultyCharacteristic.from_string(bm_raw.get("characteristic", ""))
                t_rank = DifficultyRank.from_string(bm_raw.get("difficulty", ""))
                bm_color = Color.from_hex(bm_raw.get("color")) or Color(1.0, 1.0, 1.0)
                target = next((d for d in difficulties if d.characteristic == t_char and d.difficulty_rank == t_rank), None)
                if target is not None:
                    for b in bm_raw.get("bookmarks") or []:
                        target.beatmap_difficulty.bookmarks.append(
                            Bookmark(
                                beat=float(b.get("beat", 0.0)),
                                label=str(b.get("label", "")),
                                text=str(b.get("text", "")),
                                color=bm_color,
                            )
                        )
            except Exception:
                pass

        for d in difficulties:
            d.beatmap_difficulty.bookmarks.sort(key=lambda b: b.beat)

        difficulties.sort(key=lambda d: (int(d.characteristic), int(d.difficulty_rank)))

        song_bytes = src.read_bytes(info.song_filename) or b""
        cover_bytes = src.read_bytes(info.cover_image_filename)

        return LoadedMap(
            info=info,
            difficulties=difficulties,
            song_bytes=song_bytes,
            song_filename=info.song_filename,
            cover_bytes=cover_bytes,
            source_path=str(path),
        )
    finally:
        src.close()
