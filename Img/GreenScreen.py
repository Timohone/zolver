from PIL import Image
from numba import njit
import os


GREEN_RANGE_MIN_HSV = (100, 200, 70)
GREEN_RANGE_MAX_HSV = (185, 255, 255)


@njit
def rgb_to_hsv(r, g, b):
    max_channel = max(r, g, b)
    min_channel = min(r, g, b)
    value = max_channel
    
    if min_channel == max_channel:
        return 0.0, 0.0, value
    
    saturation = (max_channel - min_channel) / max_channel
    red_component = (max_channel - r) / (max_channel - min_channel)
    green_component = (max_channel - g) / (max_channel - min_channel)
    blue_component = (max_channel - b) / (max_channel - min_channel)
    
    if r == max_channel:
        hue = blue_component - green_component
    elif g == max_channel:
        hue = 2.0 + red_component - blue_component
    else:
        hue = 4.0 + green_component - red_component
    
    hue = (hue / 6.0) % 1.0
    return hue, saturation, value


def remove_background(path, factor=0.84):
    print("Try remove background with factor ", factor)

    img = Image.open(path)
    img = img.convert("RGBA")

    pixels = img.load()
    width, height = img.size
    saturation_values = []
    
    for x_pos in range(width):
        for y_pos in range(height):
            r, g, b, a = pixels[x_pos, y_pos]

            hue_ratio, sat_ratio, val_ratio = rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            hue, saturation, val = (hue_ratio * 360, sat_ratio * 255, val_ratio * 255)

            min_hue, min_sat, min_val = GREEN_RANGE_MIN_HSV
            max_hue, max_sat, max_val = GREEN_RANGE_MAX_HSV
            
            if min_hue <= hue <= max_hue and min_val <= val <= max_val:
                saturation_values.append(saturation)

    mean_saturation = sum(saturation_values) / len(saturation_values)
    print("mean: ", mean_saturation)

    for x_pos in range(width):
        for y_pos in range(height):
            r, g, b, a = pixels[x_pos, y_pos]

            hue_ratio, sat_ratio, val_ratio = rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            hue, saturation, val = (hue_ratio * 360, sat_ratio * 255, val_ratio * 255)

            min_hue, min_sat, min_val = GREEN_RANGE_MIN_HSV
            max_hue, max_sat, max_val = GREEN_RANGE_MAX_HSV
            
            if min_hue <= hue <= max_hue and mean_saturation * factor <= saturation and min_val <= val <= max_val:
                pixels[x_pos, y_pos] = (0, 0, 0)
            else:
                pixels[x_pos, y_pos] = (255, 255, 255)

    img.save(os.path.join(os.environ["ZOLVER_TEMP_DIR"], "green_background_removed.png"))
