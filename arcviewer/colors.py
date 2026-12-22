"""Color utilities and Beat Saber environment palettes from ArcViewer ColorManager."""

from __future__ import annotations

import colorsys
from dataclasses import dataclass, replace
from typing import Optional


@dataclass
class Color:
    r: float
    g: float
    b: float
    a: float = 1.0

    def clamped(self) -> "Color":
        return Color(
            max(0.0, min(1.0, self.r)),
            max(0.0, min(1.0, self.g)),
            max(0.0, min(1.0, self.b)),
            max(0.0, min(1.0, self.a)),
        )

    def to_rgba255(self, alpha_override: Optional[float] = None) -> tuple[int, int, int, int]:
        a = self.a if alpha_override is None else alpha_override
        r = int(max(0.0, min(1.0, self.r)) * 255.0 + 0.5)
        g = int(max(0.0, min(1.0, self.g)) * 255.0 + 0.5)
        b = int(max(0.0, min(1.0, self.b)) * 255.0 + 0.5)
        ai = int(max(0.0, min(1.0, a)) * 255.0 + 0.5)
        return (r, g, b, ai)

    def to_rgb255(self) -> tuple[int, int, int]:
        r, g, b, _ = self.to_rgba255()
        return (r, g, b)

    def to_hex(self) -> str:
        r, g, b, _ = self.to_rgba255()
        return f"#{r:02x}{g:02x}{b:02x}"

    def lerp(self, other: "Color", t: float) -> "Color":
        return Color(
            self.r + (other.r - self.r) * t,
            self.g + (other.g - self.g) * t,
            self.b + (other.b - self.b) * t,
            self.a + (other.a - self.a) * t,
        )

    def lerp_hsv(self, other: "Color", t: float) -> "Color":
        h1, s1, v1 = colorsys.rgb_to_hsv(max(0.0, min(1.0, self.r)), max(0.0, min(1.0, self.g)), max(0.0, min(1.0, self.b)))
        h2, s2, v2 = colorsys.rgb_to_hsv(max(0.0, min(1.0, other.r)), max(0.0, min(1.0, other.g)), max(0.0, min(1.0, other.b)))
        dh = h2 - h1
        if dh > 0.5:
            dh -= 1.0
        elif dh < -0.5:
            dh += 1.0
        h = (h1 + dh * t) % 1.0
        s = s1 + (s2 - s1) * t
        v = v1 + (v2 - v1) * t
        r, g, b = colorsys.hsv_to_rgb(h, max(0.0, min(1.0, s)), max(0.0, v))
        return Color(r, g, b, self.a + (other.a - self.a) * t)

    def scaled(self, factor: float) -> "Color":
        return Color(self.r * factor, self.g * factor, self.b * factor, self.a)

    @staticmethod
    def from_hex(hex_str: Optional[str]) -> Optional["Color"]:
        if not hex_str:
            return None
        s = hex_str.strip().lstrip("#")
        if len(s) < 6:
            return None
        try:
            r = int(s[0:2], 16) / 255.0
            g = int(s[2:4], 16) / 255.0
            b = int(s[4:6], 16) / 255.0
            a = int(s[6:8], 16) / 255.0 if len(s) >= 8 else 1.0
            return Color(r, g, b, a)
        except ValueError:
            return None

    @staticmethod
    def from_custom_array(values: Optional[list[float]]) -> Optional["Color"]:
        if not values:
            return None
        r = float(values[0]) if len(values) > 0 else 0.0
        g = float(values[1]) if len(values) > 1 else 0.0
        b = float(values[2]) if len(values) > 2 else 0.0
        a = float(values[3]) if len(values) > 3 else 1.0
        return Color(r, g, b, a)


WHITE = Color(1.0, 1.0, 1.0, 1.0)
CLEAR = Color(0.0, 0.0, 0.0, 0.0)


@dataclass
class NullableColorPalette:
    left_note: Optional[Color] = None
    right_note: Optional[Color] = None
    light_1: Optional[Color] = None
    light_2: Optional[Color] = None
    white_light: Optional[Color] = None
    boost_light_1: Optional[Color] = None
    boost_light_2: Optional[Color] = None
    boost_white_light: Optional[Color] = None
    wall: Optional[Color] = None


@dataclass
class ColorPalette:
    left_note: Color
    right_note: Color
    light_1: Color
    light_2: Color
    white_light: Color
    boost_light_1: Color
    boost_light_2: Color
    boost_white_light: Color
    wall: Color

    def stack(self, extra: Optional[NullableColorPalette]) -> "ColorPalette":
        if extra is None:
            return self
        return ColorPalette(
            left_note=extra.left_note or self.left_note,
            right_note=extra.right_note or self.right_note,
            light_1=extra.light_1 or self.light_1,
            light_2=extra.light_2 or self.light_2,
            white_light=extra.white_light or self.white_light,
            boost_light_1=extra.boost_light_1 or self.boost_light_1,
            boost_light_2=extra.boost_light_2 or self.boost_light_2,
            boost_white_light=extra.boost_white_light or self.boost_white_light,
            wall=extra.wall or self.wall,
        )


DEFAULT_COLORS = ColorPalette(
    left_note=Color(0.7843137, 0.07843138, 0.07843138),
    right_note=Color(0.1568627, 0.5568627, 0.8235294),
    light_1=Color(0.85, 0.085, 0.085),
    light_2=Color(0.1882353, 0.675294, 1.0),
    white_light=WHITE,
    boost_light_1=Color(0.85, 0.085, 0.085),
    boost_light_2=Color(0.1882353, 0.675294, 1.0),
    boost_white_light=WHITE,
    wall=Color(1.0, 0.1882353, 0.1882353),
)

_ENVIRONMENT_PALETTES: dict[str, ColorPalette] = {
    "DefaultEnvironment": DEFAULT_COLORS,
    "TriangleEnvironment": DEFAULT_COLORS,
    "NiceEnvironment": DEFAULT_COLORS,
    "BigMirrorEnvironment": DEFAULT_COLORS,
    "DragonsEnvironment": DEFAULT_COLORS,
    "MonstercatEnvironment": DEFAULT_COLORS,
    "PanicEnvironment": DEFAULT_COLORS,
    "OriginsEnvironment": ColorPalette(
        Color(0.6792453, 0.5712628, 0.0), Color(0.7075472, 0.0, 0.5364411),
        Color(0.4910995, 0.6862745, 0.7), Color(0.03844783, 0.6862745, 0.9056604), WHITE,
        Color(0.4910995, 0.6862745, 0.7), Color(0.03844783, 0.6862745, 0.9056604), WHITE,
        Color(0.06167676, 0.2869513, 0.3962264),
    ),
    "KDAEnvironment": ColorPalette(
        Color(0.6588235, 0.2627451, 0.1607843), Color(0.5019608, 0.08235294, 0.572549),
        Color(1.0, 0.3960785, 0.2431373), Color(0.7607844, 0.1254902, 0.8666667), WHITE,
        Color(1.0, 0.3960785, 0.2431373), Color(0.7607844, 0.1254902, 0.8666667), WHITE,
        Color(1.0, 0.3960785, 0.2431373),
    ),
    "CrabRaveEnvironment": ColorPalette(
        Color(0.0, 0.7130001, 0.07806564), Color(0.04805952, 0.5068096, 0.734),
        Color(0.134568, 0.756, 0.1557533), Color(0.05647058, 0.6211764, 0.9), WHITE,
        Color(0.134568, 0.756, 0.1557533), Color(0.05647058, 0.6211764, 0.9), WHITE,
        Color(0.0, 0.8117648, 0.09019608),
    ),
    "RocketEnvironment": ColorPalette(
        Color(1.0, 0.4980392, 0.0), Color(0.0, 0.5294118, 1.0),
        Color(0.9, 0.4866279, 0.3244186), Color(0.4, 0.7180724, 1.0), WHITE,
        Color(0.9, 0.4866279, 0.3244186), Color(0.4, 0.7180724, 1.0), WHITE,
        Color(0.3176471, 0.6117647, 0.7254902),
    ),
    "GreenDayEnvironment": ColorPalette(
        Color(0.2588235, 0.7843138, 0.01960784), Color(0.0, 0.7137255, 0.6705883),
        Color(0.0, 0.7137255, 0.6705883), Color(0.2588235, 0.7843137, 0.01960784), WHITE,
        Color(0.0, 0.7137255, 0.6705883), Color(0.2588235, 0.7843137, 0.01960784), WHITE,
        Color(0.0, 0.8117648, 0.09019608),
    ),
    "TimbalandEnvironment": ColorPalette(
        Color(0.5019608, 0.5019608, 0.5019608), Color(0.1, 0.5517647, 1.0),
        Color(0.1, 0.5517647, 1.0), Color(0.1, 0.5517647, 1.0), WHITE,
        Color(0.1, 0.5517647, 1.0), Color(0.1, 0.5517647, 1.0), WHITE,
        Color(0.5019608, 0.5019608, 0.5019608),
    ),
    "FitBeatEnvironment": ColorPalette(
        Color(0.8000001, 0.6078432, 0.1568628), Color(0.7921569, 0.1607843, 0.682353),
        Color(0.8, 0.5594772, 0.5594772), Color(0.5594772, 0.5594772, 0.8), WHITE,
        Color(0.8, 0.5594772, 0.5594772), Color(0.5594772, 0.5594772, 0.8), WHITE,
        Color(0.2784314, 0.2784314, 0.4),
    ),
    "LinkinParkEnvironment": ColorPalette(
        Color(0.6627451, 0.1643608, 0.1690187), Color(0.3870196, 0.5168997, 0.5568628),
        Color(0.7529412, 0.672753, 0.5925647), Color(0.6241197, 0.6890281, 0.709), WHITE,
        Color(0.922, 0.5957885, 0.255394), Color(0.282353, 0.4586275, 0.6235294), WHITE,
        Color(0.6627451, 0.1647059, 0.172549),
    ),
    "BTSEnvironment": ColorPalette(
        Color(1.0, 0.09019607, 0.4059771), Color(0.8018868, 0.0, 0.7517689),
        Color(0.7843137, 0.1254902, 0.5010797), Color(0.6941177, 0.1254902, 0.8666667), WHITE,
        Color(0.9019608, 0.5411765, 1.0), Color(0.3490196, 0.8078431, 1.0), WHITE,
        Color(0.6698113, 0.1800908, 0.5528399),
    ),
    "KaleidoscopeEnvironment": ColorPalette(
        Color(0.65882355, 0.1254902, 0.1254902), Color(0.28235295, 0.28235295, 0.28235295),
        Color(0.65882355, 0.1254902, 0.1254902), Color(0.47058824, 0.47058824, 0.47058824), WHITE,
        Color(0.50196081, 0.0, 0.0), Color(0.49244517, 0.0, 0.53725493), WHITE,
        Color(0.25098041, 0.25098041, 0.25098041),
    ),
    "InterscopeEnvironment": ColorPalette(
        Color(0.726415, 0.62691, 0.31181), Color(0.589571, 0.297888, 0.723),
        Color(0.724254, 0.319804, 0.913725), Color(0.764706, 0.758971, 0.913725), WHITE,
        Color(0.792453, 0.429686, 0.429868), Color(0.7038, 0.715745, 0.765), WHITE,
        Color(0.588235, 0.298039, 0.721569),
    ),
    "SkrillexEnvironment": ColorPalette(
        Color(0.69803923, 0.14117648, 0.36862746), Color(0.32933334, 0.32299998, 0.38),
        Color(0.80000001, 0.28000003, 0.58594489), Color(0.06525807, 0.57800001, 0.56867743), WHITE,
        Color(0.81176478, 0.30588236, 0.30588236), Color(0.27843139, 0.80000001, 0.44597632), WHITE,
        Color(0.15686275, 0.60392159, 0.60392159),
    ),
    "BillieEnvironment": ColorPalette(
        Color(0.80000001, 0.64481932, 0.43200001), Color(0.54808509, 0.61276591, 0.63999999),
        Color(0.81960785, 0.442, 0.184), Color(0.94117647, 0.70677096, 0.56470591), WHITE,
        Color(0.80000001, 0.0, 0.0), Color(0.55686277, 0.7019608, 0.77647066), WHITE,
        Color(0.71325314, 0.56140977, 0.78301889),
    ),
    "HalloweenEnvironment": ColorPalette(
        Color(0.81960785, 0.49807876, 0.27702752), Color(0.37894738, 0.35789475, 0.40000001),
        Color(0.90196079, 0.23009226, 0.0), Color(0.46005884, 0.56889427, 0.92941177), WHITE,
        Color(0.33768433, 0.63207543, 0.33690813), Color(0.60209066, 0.3280082, 0.85849059), WHITE,
        Color(0.81960791, 0.44313729, 0.18431373),
    ),
    "GagaEnvironment": ColorPalette(
        Color(0.85, 0.4333333, 0.7833334), Color(0.4705882, 0.8, 0.4078431),
        Color(0.706, 0.649, 0.2394706), Color(0.894, 0.1625455, 0.7485644), WHITE,
        Color(0.754717, 0.3610244, 0.22071921), Color(0.0, 0.7058824, 1.0), WHITE,
        Color(0.9921569, 0.0, 0.7719755),
    ),
    "WeaveEnvironment": replace(
        DEFAULT_COLORS,
        boost_light_1=Color(0.8218409, 0.08627451, 0.8509804),
        boost_light_2=Color(0.5320754, 0.5320754, 0.5320754),
    ),
    "PyroEnvironment": ColorPalette(
        Color(0.5764706, 0.0, 0.03921569), Color(1.0, 0.6705883, 0.0),
        Color(1.0, 0.1098039, 0.2039216), Color(0.8862745, 0.7372549, 0.2627451), WHITE,
        Color(1.0, 0.0, 0.1764706), Color(0.7647059, 0.7647059, 0.7647059), WHITE,
        Color(0.8490566, 0.7037643, 0.4285333),
    ),
    "EDMEnvironment": ColorPalette(
        Color(0.6320754, 0.6320754, 0.6320754), Color(0.1764706, 0.6980392, 0.8784314),
        Color(0.08220173, 0.7169812, 0.0), Color(0.0, 0.3671638, 0.7169812), WHITE,
        Color(0.735849, 0.0, 0.1758632), Color(0.4284593, 0.0, 0.754717), WHITE,
        Color(0.1764706, 0.6980392, 0.8784314),
    ),
    "TheSecondEnvironment": replace(
        DEFAULT_COLORS,
        boost_light_1=Color(0.8235294, 0.08627451, 0.8509804),
        boost_light_2=Color(0.0, 1.0, 0.6478302),
    ),
    "LizzoEnvironment": ColorPalette(
        Color(1.0, 0.8132076, 0.3773585), Color(0.6705883, 0.254902, 0.8980392),
        Color(0.8392157, 0.6470588, 0.2156863), Color(0.8196079, 0.2392157, 0.8784314), WHITE,
        Color(1.0, 0.4, 0.5529412), Color(0.3686275, 0.7960784, 1.0), WHITE,
        Color(1.0, 0.5020987, 0.1882353),
    ),
    "TheWeekndEnvironment": ColorPalette(
        Color(0.5843138, 0.1294118, 0.1294118), Color(0.2235294, 0.2901961, 0.3294118),
        Color(1.0, 0.2979701, 0.1411765), Color(0.1668743, 0.3753689, 0.7075472), WHITE,
        Color(0.9568628, 0.6039216, 0.1215686), Color(0.5254902, 0.8274511, 0.9921569), WHITE,
        Color(0.9176471, 0.2980392, 0.007843138),
    ),
    "RockMixtapeEnvironment": ColorPalette(
        Color(0.6, 0.4233, 0.042), Color(0.6006, 0.7441199, 0.78),
        Color(0.75, 0.12, 0.162), Color(0.95, 0.5820333, 0.1615), WHITE,
        Color(0.96, 0.1344, 0.9187202), Color(0.378, 0.813, 0.9), WHITE,
        WHITE,
    ),
    "Dragons2Environment": ColorPalette(
        Color(0.7264151, 0.6587077, 0.2809719), Color(0.2509804, 0.7647059, 0.405098),
        Color(0.01960784, 0.9960785, 0.06666667), Color(0.0, 0.05490196, 1.0), WHITE,
        Color(0.9764706, 0.03137255, 0.01960784), Color(1.0, 0.8292086, 0.2264151), WHITE,
        Color(0.5548979, 0.2470588, 1.0),
    ),
    "Panic2Environment": ColorPalette(
        Color(0.9019608, 0.3333333, 0.5686275), Color(0.1529412, 0.5568628, 0.4862745),
        Color(0.6980392, 0.1137255, 0.372549), Color(0.1882353, 0.6196079, 0.6235294), WHITE,
        Color(0.9019608, 0.4470589, 0.06666667), Color(0.6365692, 0.4373443, 0.8584906), WHITE,
        Color(0.9686275, 0.3803922, 0.2745098),
    ),
    "QueenEnvironment": ColorPalette(
        Color(0.58, 0.5675714, 0.5551428), Color(0.5236231, 0.1345675, 0.6792453),
        Color(0.9333334, 0.6392157, 0.1215686), Color(0.04313726, 0.7176471, 0.8980393), WHITE,
        Color(0.7686275, 0.145098, 0.07450981), Color(0.4, 0.007843138, 0.7254902), WHITE,
        Color(0.9333334, 0.6392157, 0.1215686),
    ),
    "LinkinPark2Environment": ColorPalette(
        Color(0.6627451, 0.1643608, 0.1690187), Color(0.3870196, 0.5168997, 0.5568628),
        Color(0.6627451, 0.1647059, 0.172549), Color(0.6235294, 0.6901961, 0.7098039), WHITE,
        Color(0.922, 0.5957885, 0.255394), Color(0.282353, 0.4586275, 0.6235294), WHITE,
        Color(0.6627451, 0.1647059, 0.172549),
    ),
    "TheRollingStonesEnvironment": ColorPalette(
        Color(0.8980392, 0.0, 0.1150319), Color(0.5254902, 0.1333333, 0.6784314),
        Color(0.9529412, 0.01176471, 0.4039216), Color(0.4784314, 0.4039216, 1.0), WHITE,
        Color(0.5647059, 0.4622677, 0.0), Color(0.003921554, 0.6383545, 0.6705883), WHITE,
        Color(0.9529412, 0.01176471, 0.4039216),
    ),
    "LatticeEnvironment": ColorPalette(
        Color(0.8392157, 0.172549, 0.5456773), Color(0.0, 0.6705883, 0.9803922),
        Color(0.8941177, 0.1607843, 0.7490196), Color(0.1960784, 0.5843138, 0.7960785), WHITE,
        Color(0.5450981, 0.1333333, 0.8156863), Color(0.4039216, 0.9176471, 0.9176471), WHITE,
        Color(0.4685534, 0.7095922, 1.0),
    ),
    "DaftPunkEnvironment": ColorPalette(
        Color(0.7215686, 0.2254902, 0.1803922), Color(0.1215686, 0.6980392, 0.6901961),
        Color(1.0, 0.7017543, 0.2515723), Color(0.5215687, 0.3294118, 0.8196079), Color(0.4784314, 0.8117647, 1.0),
        Color(0.8588235, 0.0, 0.4784314), Color(0.0, 0.8196079, 0.8039216), Color(1.0, 0.834256, 0.4874213),
        Color(0.6068091, 0.0, 1.0),
    ),
    "HipHopEnvironment": ColorPalette(
        Color(1.0, 0.5843137, 0.3137255), Color(0.0156863, 0.6117647, 0.5882353),
        Color(0.9137255, 0.4941176, 0.0), Color(0.0588235, 0.8039216, 0.1843137), WHITE,
        Color(0.1411765, 1.0, 0.9686275), Color(0.227451, 0.2745098, 1.0), WHITE,
        Color(1.0, 0.3137255, 0.5529412),
    ),
    "ColliderEnvironment": ColorPalette(
        Color(0.9647059, 0.4947137, 0.1504941), Color(0.1686274, 0.5998134, 0.8588235),
        Color(0.9637059, 0.4092787, 0.0), Color(0.1686275, 0.3921569, 0.8588236), WHITE,
        Color(0.8980393, 0.03529412, 0.02352941), Color(0.854902, 0.4117647, 0.9725491), WHITE,
        Color(0.8396226, 0.09639232, 0.0),
    ),
    "BritneyEnvironment": ColorPalette(
        Color(0.9137255, 0.1411765, 0.6008013), Color(0.2484275, 0.578789, 1.0),
        Color(0.9921569, 0.01176471, 0.9882353), Color(0.1921569, 0.5058824, 0.9058824), WHITE,
        Color(1.0, 0.4591194, 0.5087922), Color(0.482353, 0.9294118, 0.7960785), WHITE,
        Color(0.8396226, 0.09639232, 0.0),
    ),
    "Monstercat2Environment": ColorPalette(
        Color(0.8745099, 0.3450981, 0.5215687), Color(0.3882353, 0.3019608, 0.6117647),
        Color(0.6196079, 0.0509804, 0.8274511), Color(0.3372549, 0.7137255, 0.1098039), WHITE,
        Color(0.7137255, 0.1098039, 0.1098039), Color(0.08627451, 0.5490196, 0.6470588), WHITE,
        Color(0.2313726, 0.1490196, 0.6392157),
    ),
    "MetallicaEnvironment": ColorPalette(
        Color(0.282353, 0.3333333, 0.4039216), Color(0.5764706, 0.7176471, 0.8235294),
        Color(0.8666667, 0.4941176, 0.3803922), Color(0.254902, 0.454902, 0.8666667), Color(0.5137255, 0.6078314, 0.6784314),
        Color(0.8588235, 0.3921569, 0.09803922), Color(0.0, 0.7490196, 0.6313726), Color(0.5137255, 0.6078314, 0.6784314),
        Color(0.8392157, 0.09803922, 0.0),
    ),
    "GridEnvironment": ColorPalette(
        Color(0.7490196, 0.5607843, 0.2705882), Color(0.4862745, 0.2392157, 0.7843137),
        Color(0.8980392, 0.6313725, 0.1647059), Color(0.6313725, 0.2823529, 0.854902), WHITE,
        Color(0.8745098, 0.0, 0.0039216), Color(0.4431373, 0.4627451, 0.9921569), WHITE,
        Color(0.7215686, 0.5058824, 0.972549),
    ),
    "ColdplayEnvironment": ColorPalette(
        Color(0.7921569, 0.2156863, 0.4588235), Color(0.5686275, 0.5921569, 0.9529412),
        Color(0.2509804, 0.0862745, 0.7098039), Color(0.4235294, 0.6745098, 1.0), WHITE,
        Color(0.7372549, 0.5882353, 0.0), Color(0.3098039, 0.7803922, 0.6509804), WHITE,
        Color(0.7647059, 0.0509804, 1.0),
    ),
}
_ENVIRONMENT_PALETTES["GreenDayGrenadeEnvironment"] = _ENVIRONMENT_PALETTES["GreenDayEnvironment"]


def get_environment_colors(environment_name: Optional[str]) -> ColorPalette:
    return _ENVIRONMENT_PALETTES.get(environment_name or "DefaultEnvironment", DEFAULT_COLORS)
