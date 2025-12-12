import cv2
import numpy as np
import os
import sys

from .Distance import real_edge_compute, generated_edge_compute
from .Extractor import Extractor
from .Mover import stick_pieces
from .utils import rotate

from .Enums import (
    Directions,
    Strategy,
    TypePiece,
    TypeEdge,
    get_opposite_direction,
    step_direction,
    rotate_direction,
    directions,
)

from .tuple_helper import (
    equals_tuple,
    add_tuple,
    sub_tuple,
    is_neighbor,
    corner_puzzle_alignment,
    display_dim,
)


class Puzzle:
    def log(self, *args):
        print(" ".join(map(str, args)))
        if self.viewer:
            self.viewer.addLog(args)

    def __init__(self, path, viewer=None, green_screen=False):
        self.pieces_ = None
        factor = 0.40
        while self.pieces_ is None:
            factor += 0.01
            self.extract = Extractor(path, viewer, green_screen, factor)
            self.pieces_ = self.extract.extract()

        self.border_pieces = [p for p in self.pieces_ if p.is_border]
        self.non_border_pieces = [p for p in self.pieces_ if not p.is_border]
        self.viewer = viewer
        self.green_ = green_screen
        self.connected_directions = []
        self.diff = {}
        self.edge_to_piece = {e: p for p in self.pieces_ for e in p.edges_}

        self.possible_dim = self.compute_possible_size(
            len(self.pieces_), len(self.border_pieces)
        )
        self.extremum = (-1, -1, 1, 1)

    def solve_puzzle(self):
        self.log(">>> START solving puzzle")

        connected_pieces = []
        border_pieces = self.border_pieces.copy()
        non_border_pieces = self.non_border_pieces.copy()

        for piece in border_pieces:
            if piece.count_borders() > 1:
                connected_pieces.append(piece)
                border_pieces.remove(piece)
                break

        self.log("Number of border pieces: ", len(border_pieces) + 1)

        self.export_pieces(
            os.path.join(os.environ["ZOLVER_TEMP_DIR"], "stick{0:03d}".format(1) + ".png"),
            os.path.join(os.environ["ZOLVER_TEMP_DIR"], "colored{0:03d}".format(1) + ".png"),
            "Border types".format(),
            "Step {0:03d}".format(1),
            display_border=True,
        )

        self.log(">>> START solve border")
        start_piece = connected_pieces[0]
        start_piece.coord = (0, 0)
        self.corner_pos = [((0, 0), start_piece)]

        for i in range(4):
            if (
                start_piece.edge_in_direction(Directions.S).connected
                and start_piece.edge_in_direction(Directions.W).connected
            ):
                break
            start_piece.rotate_edges(1)

        self.extremum = (0, 0, 1, 1)

        self.strategy = Strategy.BORDER
        connected_pieces = self.solve(connected_pieces, border_pieces)
        self.log(">>> START solve middle")
        self.strategy = Strategy.FILL
        self.solve(connected_pieces, non_border_pieces)

        self.log(">>> SAVING result...")
        self.translate_puzzle()
        self.export_pieces(os.path.join(os.environ["ZOLVER_TEMP_DIR"], "stick.png"), os.path.join(os.environ["ZOLVER_TEMP_DIR"], "colored.png"), display=False)

    def get_bbox(self):
        bboxes = [p.get_bbox() for p in self.pieces_]
        return (
            min(bbox[0] for bbox in bboxes),
            min(bbox[1] for bbox in bboxes),
            max(bbox[2] for bbox in bboxes),
            max(bbox[3] for bbox in bboxes),
        )

    def rotate_bbox(self, angle, around):
        x_min, y_min, x_max, y_max = self.get_bbox()
        rotated = [
            rotate((x, y), angle, around) for x in [x_min, x_max] for y in [y_min, y_max]
        ]
        rotated_x = [point[0] for point in rotated]
        rotated_y = [point[1] for point in rotated]
        return (
            int(min(rotated_x)),
            int(min(rotated_y)),
            int(max(rotated_x)),
            int(max(rotated_y)),
        )

    def solve(self, connected_pieces, left_pieces):
        if len(self.connected_directions) == 0:
            self.connected_directions = [
                ((0, 0), connected_pieces[0])
            ]
            self.diff = self.compute_diffs(
                left_pieces, self.diff, connected_pieces[0]
            )
        else:
            self.diff = self.add_to_diffs(left_pieces)

        while len(left_pieces) > 0:
            self.log(
                "<--- New match ---> pieces left: ",
                len(left_pieces),
                "extremum:",
                self.extremum,
                "puzzle dimension:",
                display_dim(self.possible_dim),
            )
            block_edge, piece_edge = self.best_diff(
                self.diff, self.connected_directions, left_pieces
            )
            block_piece, piece = (
                self.edge_to_piece[block_edge],
                self.edge_to_piece[piece_edge],
            )

            stick_pieces(block_edge, piece, piece_edge, final_stick=True)

            self.update_direction(block_edge, piece, piece_edge)
            self.connect_piece(
                self.connected_directions, block_piece, block_edge.direction, piece
            )

            connected_pieces.append(piece)
            del left_pieces[left_pieces.index(piece)]

            self.diff = self.compute_diffs(
                left_pieces, self.diff, piece, edge_connected=block_edge
            )

            self.export_pieces(
                os.path.join(os.environ["ZOLVER_TEMP_DIR"], "stick{0:03d}.png".format(len(self.connected_directions))),
                os.path.join(os.environ["ZOLVER_TEMP_DIR"], "colored{0:03d}.png".format(len(self.connected_directions))),
                name_colored="Step {0:03d}".format(len(self.connected_directions)),
            )

        return connected_pieces

    def compute_diffs(self, left_pieces, diff, new_connected, edge_connected=None):
        if edge_connected is not None:
            del diff[edge_connected]

        edges_to_test = [
            (piece, edge)
            for piece in left_pieces
            for edge in piece.edges_
            if not edge.connected
        ]

        for edge in new_connected.edges_:
            for _, v in diff.items():
                if edge in v:
                    del v[edge]

            if edge.connected:
                continue

            edge_diff = {}
            for piece, test_edge in edges_to_test:
                if not edge.is_compatible(test_edge):
                    continue
                for edge2 in piece.edges_:
                    edge2.backup_shape()
                stick_pieces(edge, piece, test_edge)
                if self.green_:
                    edge_diff[test_edge] = real_edge_compute(test_edge, edge)
                else:
                    edge_diff[test_edge] = generated_edge_compute(test_edge, edge)
                for edge2 in piece.edges_:
                    edge2.restore_backup_shape()

            diff[edge] = edge_diff
        return diff

    def fallback(self, diff, connected_direction, left_piece, strat=Strategy.NAIVE):
        self.log(
            "Fail to solve the puzzle with", self.strategy, "falling back to", strat
        )
        old_strat = self.strategy
        self.strategy = Strategy.NAIVE
        best_block_edge, best_edge = self.best_diff(diff, connected_direction, left_piece)
        self.strategy = old_strat
        return best_block_edge, best_edge

    def best_diff(self, diff, connected_direction, left_piece):
        best_block_edge, best_edge, _best_piece, min_diff = None, None, None, float("inf")
        x_min, y_min, x_max, y_max = self.extremum

        if self.strategy == Strategy.FILL:
            best_coords = []

            for i in range(4, -1, -1):
                best_coord = []
                for x in range(x_min, x_max + 1):
                    for y in range(y_min, y_max + 1):
                        neighbor = list(
                            filter(
                                lambda e: is_neighbor(
                                    (x, y), e[0], connected_direction
                                ),
                                connected_direction,
                            )
                        )
                        if len(neighbor) == i:
                            best_coord.append(((x, y), neighbor))
                best_coords.append(best_coord)

            for best_coord in best_coords:
                for coord, neighbor in best_coord:
                    for p in left_piece:
                        for rotation in range(4):
                            diff_score = 0
                            p.rotate_edges(1)
                            last_test = None, None
                            for block_coord, block_piece in neighbor:
                                direction_exposed = Directions(sub_tuple(coord, block_coord))
                                edge_exposed = block_piece.edge_in_direction(
                                    direction_exposed
                                )
                                edge = p.edge_in_direction(
                                    get_opposite_direction(direction_exposed)
                                )
                                if (
                                    edge_exposed.connected
                                    or edge.connected
                                    or not edge.is_compatible(edge_exposed)
                                ):
                                    diff_score = float("inf")
                                    break
                                else:
                                    diff_score += diff[edge_exposed][edge]
                                    last_test = edge_exposed, edge
                            if diff_score < min_diff:
                                best_block_edge, best_edge, min_diff = (
                                    last_test[0],
                                    last_test[1],
                                    diff_score,
                                )
                if best_edge is not None:
                    break
                elif len(best_coord):
                    self.log("Fall back to a worst", self.strategy)
            if best_edge is None:
                best_block_edge, best_edge = self.fallback(
                    diff, connected_direction, left_piece
                )
            return best_block_edge, best_edge

        elif self.strategy == Strategy.BORDER:
            best_coord = []
            for x in range(x_min, x_max + 1):
                for y in range(y_min, y_max + 1):
                    neighbor = list(
                        filter(
                            lambda e: is_neighbor((x, y), e[0], connected_direction),
                            connected_direction,
                        )
                    )
                    if len(neighbor) == 1 or (
                        len(neighbor) == 2 and len(left_piece) == 1
                    ):
                        best_coord.append(((x, y), neighbor[0]))

            for coord, neighbor in best_coord:
                for p in left_piece:
                    for rotation in range(4):
                        diff_score = 0
                        p.rotate_edges(1)
                        block_coord, block_piece = neighbor

                        direction_exposed = Directions(sub_tuple(coord, block_coord))
                        edge_exposed = block_piece.edge_in_direction(direction_exposed)
                        edge = p.edge_in_direction(
                            get_opposite_direction(direction_exposed)
                        )

                        if p.type == TypePiece.ANGLE and (
                            not corner_puzzle_alignment(coord, self.corner_pos)
                            or not self.corner_place_fit_size(coord)
                        ):
                            diff_score = float("inf")
                        if p.type == TypePiece.BORDER and self.is_edge_at_corner_place(
                            coord
                        ):
                            diff_score = float("inf")
                        if (
                            diff_score != 0
                            or edge_exposed.connected
                            or edge.connected
                            or not edge.is_compatible(edge_exposed)
                            or not p.is_border_aligned(block_piece)
                        ):
                            diff_score = float("inf")
                        else:
                            diff_score = diff[edge_exposed][edge]

                        if diff_score < min_diff:
                            best_block_edge, best_edge, min_diff = (
                                edge_exposed,
                                edge,
                                diff_score,
                            )
            if best_edge is None:
                best_block_edge, best_edge = self.fallback(
                    diff, connected_direction, left_piece, strat=Strategy.FILL
                )
            return best_block_edge, best_edge

        elif self.strategy == Strategy.NAIVE:
            for block_e, block_e_diff in diff.items():
                for e, diff_score in block_e_diff.items():
                    if diff_score < min_diff:
                        best_block_edge, best_edge, min_diff = block_e, e, diff_score
            return best_block_edge, best_edge
        return None, None

    def add_to_diffs(self, left_pieces):
        edges_to_test = [
            (piece, edge)
            for piece in left_pieces
            for edge in piece.edges_
            if not edge.connected
        ]

        for edge, edge_diff in self.diff.items():
            for piece, test_edge in edges_to_test:
                if not edge.is_compatible(test_edge):
                    continue
                for edge2 in piece.edges_:
                    edge2.backup_shape()
                stick_pieces(edge, piece, test_edge)
                if self.green_:
                    edge_diff[test_edge] = real_edge_compute(test_edge, edge)
                else:
                    edge_diff[test_edge] = generated_edge_compute(test_edge, edge)
                for edge2 in piece.edges_:
                    edge2.restore_backup_shape()

        return self.diff

    def update_direction(self, edge, piece, piece_edge):
        opposite_dir = get_opposite_direction(edge.direction)
        step = step_direction(opposite_dir, piece_edge.direction)
        for piece_edge_item in piece.edges_:
            piece_edge_item.direction = rotate_direction(piece_edge_item.direction, step)

    def connect_piece(self, connected_directions, current_piece, direction, piece):
        old_coord = list(filter(lambda x: x[1] == current_piece, connected_directions))[0][0]
        new_coord = add_tuple(old_coord, direction.value)

        for coord, p in connected_directions:
            for dir_item in directions:
                if equals_tuple(coord, add_tuple(new_coord, dir_item.value)):
                    for edge in piece.edges_:
                        if edge.direction == dir_item:
                            edge.connected = True
                            break
                    for edge in p.edges_:
                        if edge.direction == get_opposite_direction(dir_item):
                            edge.connected = True
                            break
        connected_directions.append((new_coord, piece))

        x_min, y_min, x_max, y_max = self.extremum
        coeff = [1, 1, 1, 1]
        for i, dir_item in enumerate(directions):
            if piece.edge_in_direction(dir_item).connected:
                coeff[i] = 0
        self.extremum = (
            min(x_min, new_coord[0] - coeff[3]),
            min(y_min, new_coord[1] - coeff[2]),
            max(x_max, new_coord[0] + coeff[1]),
            max(y_max, new_coord[1] + coeff[0]),
        )

        if piece.type == TypePiece.ANGLE:
            self.corner_place_fit_size(new_coord, update_dim=True)
            self.corner_pos.append((new_coord, piece))
        else:
            self.update_dimension()

        piece.coord = (new_coord[1], new_coord[0])
        self.log("Placed:", piece.type, "at", piece.coord)

    def translate_puzzle(self):
        min_x = sys.maxsize
        min_y = sys.maxsize
        for piece in self.pieces_:
            for edge in piece.edges_:
                for pixel in edge.shape:
                    if pixel[0] < min_x:
                        min_x = pixel[0]
                    if pixel[1] < min_y:
                        min_y = pixel[1]

        for piece in self.pieces_:
            for edge in piece.edges_:
                for idx, _ in enumerate(edge.shape):
                    edge.shape[idx] += (-min_x, -min_y)

        for piece in self.pieces_:
            piece.translate(min_x, min_y)

    def export_pieces(
        self,
        path_contour,
        path_colored,
        name_contour=None,
        name_colored=None,
        display=True,
        display_border=False,
    ):
        if not display and not self.viewer:
            return

        x_min, y_min, x_max, y_max = self.get_bbox()
        colored_img = np.zeros((x_max - x_min, y_max - y_min, 3))
        border_img = np.zeros((x_max - x_min, y_max - y_min, 3))

        for piece in self.pieces_:
            tmp = [
                (x - x_min, y - y_min, c)
                for (x, y), c in piece.pixels.items()
                if 0 <= x - x_min < colored_img.shape[0]
                and 0 <= y - y_min < colored_img.shape[1]
            ]
            x_coords, y_coords, colors = (
                list(map(lambda e: int(e[0]), tmp)),
                list(map(lambda e: int(e[1]), tmp)),
                list(map(lambda e: e[2], tmp)),
            )
            colored_img[x_coords, y_coords] = colors

            if display_border:
                for edge in piece.edges_:
                    for y, x in edge.shape:
                        y, x = y - y_min, x - x_min
                        if (
                            0 <= y < border_img.shape[1]
                            and 0 <= x < border_img.shape[0]
                        ):
                            rgb = (0, 0, 0)
                            if edge.type == TypeEdge.HOLE:
                                rgb = (102, 178, 255)
                            if edge.type == TypeEdge.HEAD:
                                rgb = (255, 255, 102)
                            if edge.type == TypeEdge.UNDEFINED:
                                rgb = (255, 0, 0)
                            if edge.connected:
                                rgb = (0, 255, 0)
                            border_img[x, y, 0] = rgb[2]
                            border_img[x, y, 1] = rgb[1]
                            border_img[x, y, 2] = rgb[0]
                cv2.imwrite(path_contour, border_img)
                if self.viewer:
                    self.viewer.addImage(name_contour, path_contour, display=False)

        cv2.imwrite(path_colored, colored_img)
        if self.viewer:
            self.viewer.addImage(name_colored, path_colored)

    def compute_possible_size(self, nb_piece, nb_border) -> list[tuple]:
        nb_edge_border = nb_border - 4
        nb_middle = nb_piece - nb_border
        possibilities = []
        for i in range(nb_edge_border // 2 + 1):
            w, h = i, (nb_edge_border // 2) - i
            if w * h == nb_middle:
                possibilities.append((w + 1, h + 1))
        self.log(
            "Possible sizes: (",
            nb_piece,
            "pieces with",
            nb_border,
            "borders among them):",
            display_dim(possibilities),
        )
        return possibilities

    def corner_place_fit_size(self, coord, update_dim=False):
        def almost_equals(idx, target, val):
            return val[idx] == target or val[idx] == -target

        if len(self.possible_dim) == 1:
            return (
                coord[0] == 0
                or coord[0] == self.possible_dim[0][0]
                or coord[0] == -self.possible_dim[0][0]
            ) and (
                coord[1] == 0
                or coord[1] == self.possible_dim[0][1]
                or coord[0] == -self.possible_dim[0][1]
            )

        if coord[0] == 0:
            filtered = list(
                filter(lambda x: almost_equals(1, coord[1], x), self.possible_dim)
            )
            if len(filtered):
                if update_dim and len(filtered) != len(self.possible_dim):
                    self.log(
                        "Update possible dimensions with corner place:",
                        display_dim(filtered),
                    )
                    self.possible_dim = filtered
                return True
            else:
                return False
        elif coord[1] == 0:
            filtered = list(
                filter(lambda x: almost_equals(0, coord[0], x), self.possible_dim)
            )
            if len(filtered):
                if update_dim and len(filtered) != len(self.possible_dim):
                    self.log(
                        "Update possible dimensions with corner place:",
                        display_dim(filtered),
                    )
                    self.possible_dim = filtered
                return True
            else:
                return False
        return False

    def is_edge_at_corner_place(self, coord):
        if len(self.possible_dim) == 1:
            return (
                coord[0] == 0
                or coord[0] == self.possible_dim[0][0]
                or coord[0] == -self.possible_dim[0][0]
            ) and (
                coord[1] == 0
                or coord[1] == self.possible_dim[0][1]
                or coord[0] == -self.possible_dim[0][1]
            )
        return False

    def update_dimension(self):
        if len(self.possible_dim) == 1:
            return
        dims = []
        _, _, max_x, max_y = self.extremum
        for x, y in self.possible_dim:
            if max_x <= x and max_y <= y:
                dims.append((x, y))
        if len(dims) != len(self.possible_dim):
            self.log(
                "Update possible dimensions with extremum",
                self.extremum,
                ":",
                display_dim(dims),
            )
            self.possible_dim = dims
