import numpy as np

from .utils import rotate, angle_between


def stick_pieces(block_edge, piece, edge, final_stick=False):
    translation = np.subtract(block_edge.shape[0], edge.shape[-1])

    block_vector = np.subtract(block_edge.shape[0], block_edge.shape[-1])
    piece_vector = np.subtract(edge.shape[0], edge.shape[-1])
    angle = angle_between(
        (block_vector[0], block_vector[1], 0), (-piece_vector[0], -piece_vector[1], 0)
    )

    for piece_edge in piece.edges_:
        piece_edge.shape += translation

    for piece_edge in piece.edges_:
        for i, point in enumerate(piece_edge.shape):
            piece_edge.shape[i] = rotate(point, -angle, block_edge.shape[0])

    if final_stick:
        block_x, block_y = block_edge.shape[0][0], block_edge.shape[0][1]

        piece.translate(translation[1], translation[0])

        x_min, y_min, x_max, y_max = piece.get_bbox()
        x_min2, y_min2, x_max2, y_max2 = piece.rotate_bbox(angle, (block_y, block_x))

        img_piece = piece.get_image()

        pixels = {}
        for pixel_x in range(x_min2, x_max2 + 1):
            for pixel_y in range(y_min2, y_max2 + 1):
                rotated_x, rotated_y = rotate((pixel_x, pixel_y), -angle, (block_y, block_x))
                rotated_x, rotated_y = int(rotated_x), int(rotated_y)
                if (
                    x_min <= rotated_x <= x_max
                    and y_min <= rotated_y <= y_max
                    and img_piece[rotated_x - x_min, rotated_y - y_min][0] != -1
                ):
                    pixels[(pixel_x, pixel_y)] = img_piece[rotated_x - x_min, rotated_y - y_min]
        piece.pixels = pixels
