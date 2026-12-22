"""Easing functions matching ArcViewer's Easings and BeatSaberEasings."""

import math
from enum import IntEnum


def clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def linear(x: float) -> float:
    return x


def step(x: float) -> float:
    return math.floor(x)


def sine_in(x: float) -> float:
    return 1.0 - math.cos((x * math.pi) / 2.0)


def sine_out(x: float) -> float:
    return math.sin((x * math.pi) / 2.0)


def sine_in_out(x: float) -> float:
    return -(math.cos(math.pi * x) - 1.0) / 2.0


def quad_in(x: float) -> float:
    return x * x


def quad_out(x: float) -> float:
    return 1.0 - (1.0 - x) * (1.0 - x)


def quad_in_out(x: float) -> float:
    return 2.0 * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 2) / 2.0


def cubic_in(x: float) -> float:
    return x * x * x


def cubic_out(x: float) -> float:
    return 1.0 - (1.0 - x) ** 3


def cubic_in_out(x: float) -> float:
    return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def quart_in(x: float) -> float:
    return x * x * x * x


def quart_out(x: float) -> float:
    return 1.0 - (1.0 - x) ** 4


def quart_in_out(x: float) -> float:
    return 8.0 * x * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 4) / 2.0


def quint_in(x: float) -> float:
    return x ** 5


def quint_out(x: float) -> float:
    return 1.0 - (1.0 - x) ** 5


def quint_in_out(x: float) -> float:
    return 16.0 * (x ** 5) if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 5) / 2.0


def expo_in(x: float) -> float:
    return 0.0 if x == 0.0 else 2.0 ** (10.0 * x - 10.0)


def expo_out(x: float) -> float:
    return 1.0 if x == 1.0 else 1.0 - 2.0 ** (-10.0 * x)


def expo_in_out(x: float) -> float:
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    if x < 0.5:
        return (2.0 ** (20.0 * x - 10.0)) / 2.0
    return (2.0 - 2.0 ** (-20.0 * x + 10.0)) / 2.0


def circ_in(x: float) -> float:
    return 1.0 - math.sqrt(max(0.0, 1.0 - x * x))


def circ_out(x: float) -> float:
    return math.sqrt(max(0.0, 1.0 - (x - 1.0) ** 2))


def circ_in_out(x: float) -> float:
    if x < 0.5:
        return (1.0 - math.sqrt(max(0.0, 1.0 - (2.0 * x) ** 2))) / 2.0
    return (math.sqrt(max(0.0, 1.0 - (-2.0 * x + 2.0) ** 2)) + 1.0) / 2.0


_C1 = 1.70158
_C2 = _C1 * 1.525
_C3 = _C1 + 1.0


def back_in(x: float) -> float:
    return _C3 * x * x * x - _C1 * x * x


def back_out(x: float) -> float:
    return 1.0 + _C3 * ((x - 1.0) ** 3) + _C1 * ((x - 1.0) ** 2)


def back_in_out(x: float) -> float:
    if x < 0.5:
        return (((2.0 * x) ** 2) * ((_C2 + 1.0) * 2.0 * x - _C2)) / 2.0
    return (((2.0 * x - 2.0) ** 2) * ((_C2 + 1.0) * (x * 2.0 - 2.0) + _C2) + 2.0) / 2.0


_C4 = (2.0 * math.pi) / 3.0
_C5 = (2.0 * math.pi) / 4.5


def elastic_in(x: float) -> float:
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    return -(2.0 ** (10.0 * x - 10.0)) * math.sin((x * 10.0 - 10.75) * _C4)


def elastic_out(x: float) -> float:
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    return (2.0 ** (-10.0 * x)) * math.sin((x * 10.0 - 0.75) * _C4) + 1.0


def elastic_in_out(x: float) -> float:
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    if x < 0.5:
        return -((2.0 ** (20.0 * x - 10.0)) * math.sin((20.0 * x - 11.125) * _C5)) / 2.0
    return ((2.0 ** (-20.0 * x + 10.0)) * math.sin((20.0 * x - 11.125) * _C5)) / 2.0 + 1.0


_N1 = 7.5625
_D1 = 2.75


def bounce_out(x: float) -> float:
    if x < 1.0 / _D1:
        return _N1 * x * x
    if x < 2.0 / _D1:
        x -= 1.5 / _D1
        return _N1 * x * x + 0.75
    if x < 2.5 / _D1:
        x -= 2.25 / _D1
        return _N1 * x * x + 0.9375
    x -= 2.625 / _D1
    return _N1 * x * x + 0.984375


def bounce_in(x: float) -> float:
    return 1.0 - bounce_out(1.0 - x)


def bounce_in_out(x: float) -> float:
    if x < 0.5:
        return (1.0 - bounce_out(1.0 - 2.0 * x)) / 2.0
    return (1.0 + bounce_out(2.0 * x - 1.0)) / 2.0


def beat_saber_in_out_back(t: float) -> float:
    if t < 0.517:
        return 5.014 * t * t * t
    a = (1.665 * (t - 0.4) - 1.0) ** 3
    b = (1.665 * (t - 0.4) - 1.0) ** 2
    return 1.0 + 2.70158 * a + 1.70158 * b


def beat_saber_in_out_elastic(t: float) -> float:
    if t < 0.3:
        return 37.037 * t * t * t
    return (2.0 ** (-10.0 * (t - 0.2))) * math.sin(t * 10.0 * 2.0943952) + 1.0


def beat_saber_in_out_bounce(t: float) -> float:
    if t < 0.36363637:
        return 20.796 * t * t * t
    if t < 0.72727275:
        t -= 0.54545456
        return 7.5625 * t * t + 0.75
    if t < 0.90909094:
        t -= 0.8181818
        return 7.5625 * t * t + 0.9375
    t -= 0.95454544
    return 7.5625 * t * t + 0.984375


_STRING_EASINGS = {
    "easeInSine": sine_in,
    "easeOutSine": sine_out,
    "easeInOutSine": sine_in_out,
    "easeInQuad": quad_in,
    "easeOutQuad": quad_out,
    "easeInOutQuad": quad_in_out,
    "easeInCubic": cubic_in,
    "easeOutCubic": cubic_out,
    "easeInOutCubic": cubic_in_out,
    "easeInQuart": quart_in,
    "easeOutQuart": quart_out,
    "easeInOutQuart": quart_in_out,
    "easeInQuint": quint_in,
    "easeOutQuint": quint_out,
    "easeInOutQuint": quint_in_out,
    "easeInExpo": expo_in,
    "easeOutExpo": expo_out,
    "easeInOutExpo": expo_in_out,
    "easeInCirc": circ_in,
    "easeOutCirc": circ_out,
    "easeInOutCirc": circ_in_out,
    "easeInBack": back_in,
    "easeOutBack": back_out,
    "easeInOutBack": back_in_out,
    "easeInElastic": elastic_in,
    "easeOutElastic": elastic_out,
    "easeInOutElastic": elastic_in_out,
    "easeInBounce": bounce_in,
    "easeOutBounce": bounce_out,
    "easeInOutBounce": bounce_in_out,
    "easeStep": step,
    "easeLinear": linear,
}


def ease_from_string(name: str | None, x: float) -> float:
    fn = _STRING_EASINGS.get(name or "easeLinear", linear)
    return fn(x)


class BeatSaberEasingType(IntEnum):
    NONE = -1
    LINEAR = 0
    IN_QUAD = 1
    OUT_QUAD = 2
    IN_OUT_QUAD = 3
    IN_SINE = 4
    OUT_SINE = 5
    IN_OUT_SINE = 6
    IN_CUBIC = 7
    OUT_CUBIC = 8
    IN_OUT_CUBIC = 9
    IN_QUART = 10
    OUT_QUART = 11
    IN_OUT_QUART = 12
    IN_QUINT = 13
    OUT_QUINT = 14
    IN_OUT_QUINT = 15
    IN_EXPO = 16
    OUT_EXPO = 17
    IN_OUT_EXPO = 18
    IN_CIRC = 19
    OUT_CIRC = 20
    IN_OUT_CIRC = 21
    IN_BACK = 22
    OUT_BACK = 23
    IN_OUT_BACK = 24
    IN_ELASTIC = 25
    OUT_ELASTIC = 26
    IN_OUT_ELASTIC = 27
    IN_BOUNCE = 28
    OUT_BOUNCE = 29
    IN_OUT_BOUNCE = 30
    BEAT_SABER_IN_OUT_BACK = 100
    BEAT_SABER_IN_OUT_ELASTIC = 101
    BEAT_SABER_IN_OUT_BOUNCE = 102


_BS_EASING_MAP = {
    BeatSaberEasingType.LINEAR: linear,
    BeatSaberEasingType.IN_QUAD: quad_in,
    BeatSaberEasingType.OUT_QUAD: quad_out,
    BeatSaberEasingType.IN_OUT_QUAD: quad_in_out,
    BeatSaberEasingType.IN_SINE: sine_in,
    BeatSaberEasingType.OUT_SINE: sine_out,
    BeatSaberEasingType.IN_OUT_SINE: sine_in_out,
    BeatSaberEasingType.IN_CUBIC: cubic_in,
    BeatSaberEasingType.OUT_CUBIC: cubic_out,
    BeatSaberEasingType.IN_OUT_CUBIC: cubic_in_out,
    BeatSaberEasingType.IN_QUART: quart_in,
    BeatSaberEasingType.OUT_QUART: quart_out,
    BeatSaberEasingType.IN_OUT_QUART: quart_in_out,
    BeatSaberEasingType.IN_QUINT: quint_in,
    BeatSaberEasingType.OUT_QUINT: quint_out,
    BeatSaberEasingType.IN_OUT_QUINT: quint_in_out,
    BeatSaberEasingType.IN_EXPO: expo_in,
    BeatSaberEasingType.OUT_EXPO: expo_out,
    BeatSaberEasingType.IN_OUT_EXPO: expo_in_out,
    BeatSaberEasingType.IN_CIRC: circ_in,
    BeatSaberEasingType.OUT_CIRC: circ_out,
    BeatSaberEasingType.IN_OUT_CIRC: circ_in_out,
    BeatSaberEasingType.IN_BACK: back_in,
    BeatSaberEasingType.OUT_BACK: back_out,
    BeatSaberEasingType.IN_OUT_BACK: back_in_out,
    BeatSaberEasingType.IN_ELASTIC: elastic_in,
    BeatSaberEasingType.OUT_ELASTIC: elastic_out,
    BeatSaberEasingType.IN_OUT_ELASTIC: elastic_in_out,
    BeatSaberEasingType.IN_BOUNCE: bounce_in,
    BeatSaberEasingType.OUT_BOUNCE: bounce_out,
    BeatSaberEasingType.IN_OUT_BOUNCE: bounce_in_out,
    BeatSaberEasingType.BEAT_SABER_IN_OUT_BACK: beat_saber_in_out_back,
    BeatSaberEasingType.BEAT_SABER_IN_OUT_ELASTIC: beat_saber_in_out_elastic,
    BeatSaberEasingType.BEAT_SABER_IN_OUT_BOUNCE: beat_saber_in_out_bounce,
}

_ILLEGAL_BEATMAP_EASINGS = {
    BeatSaberEasingType.IN_SINE,
    BeatSaberEasingType.OUT_SINE,
    BeatSaberEasingType.IN_OUT_SINE,
    BeatSaberEasingType.IN_CUBIC,
    BeatSaberEasingType.OUT_CUBIC,
    BeatSaberEasingType.IN_OUT_CUBIC,
    BeatSaberEasingType.IN_QUART,
    BeatSaberEasingType.OUT_QUART,
    BeatSaberEasingType.IN_OUT_QUART,
    BeatSaberEasingType.IN_QUINT,
    BeatSaberEasingType.OUT_QUINT,
    BeatSaberEasingType.IN_OUT_QUINT,
    BeatSaberEasingType.IN_EXPO,
    BeatSaberEasingType.OUT_EXPO,
    BeatSaberEasingType.IN_OUT_EXPO,
}


def beat_saber_ease(t: float, easing: int) -> float:
    try:
        et = BeatSaberEasingType(easing)
    except ValueError:
        et = BeatSaberEasingType.NONE
    if et == BeatSaberEasingType.NONE:
        return 1.0 if t >= 1.0 else 0.0
    fn = _BS_EASING_MAP.get(et)
    if fn is None:
        return 1.0 if t >= 1.0 else 0.0
    return fn(t)


def beatmap_ease(t: float, easing: int) -> float:
    try:
        et = BeatSaberEasingType(easing)
    except ValueError:
        et = BeatSaberEasingType.NONE
    if et in _ILLEGAL_BEATMAP_EASINGS:
        return beat_saber_ease(t, BeatSaberEasingType.NONE)
    return beat_saber_ease(t, et)
