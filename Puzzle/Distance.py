import math

import numpy as np
from numba import njit


@njit(cache=True)
def rgb2hsl(r, g, b):
    r_norm = r / 255
    g_norm = g / 255
    b_norm = b / 255
    min_val = min(r_norm, g_norm, b_norm)
    max_val = max(r_norm, g_norm, b_norm)
    lightness = (max_val + min_val) / 2
    hue = lightness
    saturation = lightness
    
    if max_val == min_val:
        return 0, 0, lightness

    delta = max_val - min_val
    saturation = delta / (2 - max_val - min_val) if lightness > 0.5 else delta / (max_val + min_val)
    
    if max_val == r_norm:
        hue = (g_norm - b_norm) / delta + (6 if g_norm < b_norm else 0)
    elif max_val == g_norm:
        hue = (b_norm - r_norm) / delta + 2
    elif max_val == b_norm:
        hue = (r_norm - g_norm) / delta + 4
    
    return hue / 6, saturation, lightness


@njit(cache=True)
def rgb2lab(r, g, b, drop_l=False):
    exponent = 1 / 3

    r_linear = r / 255
    r_linear = (((r_linear + 0.055) / 1.055) ** 2.4 if r_linear > 0.04045 else r_linear / 12.92) * 100

    g_linear = g / 255
    g_linear = (((g_linear + 0.055) / 1.055) ** 2.4 if g_linear > 0.04045 else g_linear / 12.92) * 100

    b_linear = b / 255
    b_linear = (((b_linear + 0.055) / 1.055) ** 2.4 if b_linear > 0.04045 else b_linear / 12.92) * 100

    x_val = r_linear * 0.4124 + g_linear * 0.3576 + b_linear * 0.1805
    x_val = round(x_val, 4) / 95.047
    x_val = x_val**exponent if x_val > 0.008856 else (7.787 * x_val) + (16.0 / 116.0)

    y_val = r_linear * 0.2126 + g_linear * 0.7152 + b_linear * 0.0722
    y_val = round(y_val, 4) / 100.0
    y_val = y_val**exponent if y_val > 0.008856 else (7.787 * y_val) + (16.0 / 116.0)

    z_val = r_linear * 0.0193 + g_linear * 0.1192 + b_linear * 0.9505
    z_val = round(z_val, 4) / 108.883
    z_val = z_val**exponent if z_val > 0.008856 else (7.787 * z_val) + (16.0 / 116.0)

    L_comp = (116.0 * y_val) - 16
    a_comp = 500.0 * (x_val - y_val)
    b_comp = 200.0 * (y_val - z_val)

    return round(L_comp, 4) if not drop_l else 0.0, round(a_comp, 4), round(b_comp, 4)


@njit(cache=True)
def dist(p1, p2):
    return math.sqrt((p2[0] - p1[0]) ** 2 + (p1[1] - p2[1]) ** 2)


@njit(cache=True)
def dist_edge(e1_begin, e1_end, e2_begin, e2_end):
    edge1_dist = dist(e1_begin, e1_end)
    edge2_dist = dist(e2_begin, e2_end)
    difference = math.fabs(edge1_dist - edge2_dist)
    average = (edge1_dist + edge2_dist) / 2
    return difference, average


@njit(cache=True)
def have_edges_similar_length(e1_begin, e1_end, e2_begin, e2_end, percent):
    difference, average = dist_edge(e1_begin, e1_end, e2_begin, e2_end)
    return difference < (average * percent)


def normalize_vect_len(e1, e2):
    longest = e1 if len(e1) > len(e2) else e2
    shortest = e2 if len(e1) > len(e2) else e1
    return shortest, longest


def diff_match_edges(e1, e2, reverse=True):
    shortest, longest = normalize_vect_len(e1, e2)
    total_diff = 0
    for i, point in enumerate(shortest):
        ratio = i / len(shortest)
        j = int(len(longest) * ratio)
        point1 = longest[j]
        point2 = shortest[len(shortest) - i - 1] if reverse else shortest[i]
        total_diff += (point2 - point1) ** 2
    return total_diff / len(shortest)


def diff_match_edges2(e1, e2, reverse=True, threshold=5, pad=False):
    if e2.shape[0] > e1.shape[0]:
        e1, e2 = e2, e1

    if pad:
        pad_length = (e1.shape[0] - e2.shape[0]) // 2
        pad_left, pad_right = (
            pad_length,
            (
                pad_length
                if pad_length * 2 == (e1.shape[0] - e2.shape[0])
                else pad_length + 1
            ),
        )

        e2 = np.lib.pad(
            e2, ((pad_left, pad_right), (0, 0)), "constant", constant_values=(0, 0)
        )
    else:
        e1 = e1[: e2.shape[0]]

    if reverse:
        e2 = np.flip(e2, 0)
    distances = np.linalg.norm(e1 - e2, axis=1)
    return np.sum(distances > threshold) / e1.shape[0]


@njit(cache=True)
def dist_color(t1_0, t1_1, t1_2, t2_0, t2_1, t2_2):
    return np.sqrt((t1_0 - t2_0) ** 2 + (t1_1 - t2_1) ** 2 + (t1_2 - t2_2) ** 2)


def euclidean_distance(e1_lab_colors, e2_lab_colors):
    length1 = len(e1_lab_colors)
    length2 = len(e2_lab_colors)
    max_length = max(length1, length2)
    factor1 = length1 / max_length
    factor2 = length2 / max_length
    return sum(
        [
            dist_color(*e1_lab_colors[int(factor1 * i)], *e2_lab_colors[int(factor2 * i)])
            for i in range(max_length)
        ]
    )


@njit(cache=True)
def hue2rgb(base, chroma, hue_temp):
    if hue_temp < 0:
        hue_temp += 1
    if hue_temp > 1:
        hue_temp -= 1
    if hue_temp < 1 / 6:
        return base + (chroma - base) * 6 * hue_temp
    if hue_temp < 1 / 2:
        return chroma
    if hue_temp < 2 / 3:
        return base + (chroma - base) * (2 / 3 - hue_temp) * 6
    return base


@njit(cache=True)
def hsl2rgb(hue, saturation, lightness):
    if saturation == 0:
        return lightness, lightness, lightness
    chroma = lightness * (1 + saturation) if lightness < 0.5 else lightness + saturation - lightness * saturation
    base = 2 * lightness - chroma
    return (
        hue2rgb(base, chroma, hue + 1.0 / 3) * 255,
        hue2rgb(base, chroma, hue) * 255,
        hue2rgb(base, chroma, hue - 1.0 / 3) * 255,
    )


def get_colors(edge):
    return [
        rgb2lab(*hsl2rgb(color_hsl[0], color_hsl[1], color_hsl[2]), drop_l=True) for color_hsl in edge.color
    ]


def real_edge_compute(e1, e2):
    if not have_edges_similar_length(
        e1.shape[0], e1.shape[-1], e2.shape[0], e2.shape[-1], 0.20
    ):
        return float("inf")

    e1_lab_colors = get_colors(e1)
    e2_lab_colors = get_colors(e2)
    return min(
        euclidean_distance(e1_lab_colors, e2_lab_colors),
        euclidean_distance(e1_lab_colors, e2_lab_colors[::-1]),
    )


def generated_edge_compute(e1, e2):
    shape_score, dist_value = dist_edge(
        e1.shape[0], e1.shape[-1], e2.shape[0], e2.shape[-1]
    )

    edge_shape_score = diff_match_edges2(np.array(e1.shape), np.array(e2.shape))
    sigmoid_k = -1.05
    edge_shape_score = (sigmoid_k * edge_shape_score) / (sigmoid_k - edge_shape_score + 1)

    e1_lab_colors = get_colors(e1)
    e2_lab_colors = get_colors(e2)
    color_distance = min(
        euclidean_distance(e1_lab_colors, e2_lab_colors),
        euclidean_distance(e1_lab_colors, e2_lab_colors[::-1]),
    )
    return color_distance * (1.0 + math.sqrt(shape_score) * 0.3) * (1.0 + edge_shape_score * 0.001)
