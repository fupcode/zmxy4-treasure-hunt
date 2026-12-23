"""从墙壁线条重建格网，并把图像观测转换成局部迷宫。"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class GridDetectionError(ValueError):
    """当前画面不足以可靠重建格网。"""


class Grid:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.vertical_lines = None
        self.horizontal_lines = None
        self.vertical_start_small = True
        self.horizontal_start_small = True
        self.interval0x = self.interval0y = 0
        self.interval1x = self.interval1y = 0

    def plot(self, img):
        h, w = img.shape
        for x in self.vertical_lines:
            cv2.line(img, (x, 0), (x, h), 100, 2)
        for y in self.horizontal_lines:
            cv2.line(img, (0, y), (w, y), 100, 2)

        return img

    def analyze(self, image, char_coord, treasure_coords, valid_pixels=None):
        if self.horizontal_lines is None or self.vertical_lines is None:
            raise GridDetectionError("尚未检测到格网")
        rows = len(self.horizontal_lines) - 1
        cols = len(self.vertical_lines) - 1
        view = np.zeros((rows, cols), dtype=np.uint8)

        view[self.horizontal_start_small::2, self.vertical_start_small::2] = 1
        view[1-self.horizontal_start_small::2, 1-self.vertical_start_small::2] = 2

        for r in range(rows):
            for c in range(cols):
                if view[r, c] == 0:
                    cell = image[self.horizontal_lines[r]:self.horizontal_lines[r + 1],
                                 self.vertical_lines[c]:self.vertical_lines[c + 1]]
                    if cell.size == 0:
                        raise GridDetectionError("格网包含空单元格")
                    if valid_pixels is not None:
                        visible = valid_pixels[self.horizontal_lines[r]:self.horizontal_lines[r + 1],
                                               self.vertical_lines[c]:self.vertical_lines[c + 1]]
                        if np.mean(visible) < 0.6:
                            # 0 只表示本帧无法观测；完整地图不会因此被修改。
                            continue
                        cell = cell[visible]
                    avg_val = np.mean(cell)
                    view[r, c] = 2 if avg_val > 100 else 3

        # 标注宝箱位置
        for treasure_coord in treasure_coords:
            treasure_row = np.digitize([treasure_coord[1]], self.horizontal_lines)[0] - 1
            treasure_col = np.digitize([treasure_coord[0]], self.vertical_lines)[0] - 1
            # 判断坐标是否越界
            if 0 <= treasure_row < view.shape[0] and 0 <= treasure_col < view.shape[1]:
                view[treasure_row, treasure_col] = 4

        # 标注人物位置
        view_char, offset = self.calculate_character_position(char_coord)
        return view, view_char, offset

    def shows_empty_floor(self, row, col, observation, character):
        left, right = self.vertical_lines[col:col + 2]
        top, bottom = self.horizontal_lines[row:row + 2]
        # Sample the central half of the room, away from walls and grass at the edges.
        margin_x, margin_y = (right - left) // 4, (bottom - top) // 4
        left, right = left + margin_x, right - margin_x
        top, bottom = top + margin_y, bottom - margin_y
        dx = max(left - character.x, character.x - (right - 1), 0)
        dy = max(top - character.y, character.y - (bottom - 1), 0)
        if dx * dx + dy * dy <= character.radius ** 2:
            return False
        region = np.s_[top:bottom, left:right]
        valid = observation.valid_pixels
        return ((valid is None or valid[region].all())
                and np.mean(observation.floor_pixels[region]) >= 0.95)

    def calculate_character_position(self, char_coord):
        char_row = np.digitize([char_coord[1]], self.horizontal_lines)[0] - 1
        char_col = np.digitize([char_coord[0]], self.vertical_lines)[0] - 1
        if not (0 <= char_row < len(self.horizontal_lines) - 1 and
                0 <= char_col < len(self.vertical_lines) - 1):
            raise GridDetectionError("人物位置超出可见格网")
        if char_row % 2 == self.horizontal_start_small and char_col % 2 == self.vertical_start_small:
            # 计算格子的中心点坐标
            cell_center_x = self.vertical_lines[char_col] + self.interval1x / 2
            cell_center_y = self.horizontal_lines[char_row] + self.interval1y / 2
            # 计算相对于格子中心的偏移
            offset_x = char_coord[0] - cell_center_x
            offset_y = char_coord[1] - cell_center_y
            # 计算相对的偏移度
            offset_degree_x = offset_x / self.interval1x * 2
            offset_degree_y = offset_y / self.interval1y * 2

            return (char_row, char_col), (offset_degree_x, offset_degree_y)
        else:
            return (char_row, char_col), (0, 0)

    def update(self, vertical_lines, horizontal_lines):
        def interval(lines):
            merged = [lines[0]]
            for line in lines[1:]:
                if line - merged[-1] > 4:
                    merged.append(line)
            return np.asarray(merged), np.diff(merged)

        vertical_lines = np.sort(np.asarray(vertical_lines, dtype=float))
        horizontal_lines = np.sort(np.asarray(horizontal_lines, dtype=float))
        if (len(vertical_lines) < 3 or len(horizontal_lines) < 3 or
                not np.all(np.isfinite(vertical_lines)) or not np.all(np.isfinite(horizontal_lines))):
            raise GridDetectionError("检测到的水平线或垂直线不足")

        vertical_lines, intervalsX = interval(vertical_lines)
        horizontal_lines, intervalsY = interval(horizontal_lines)

        if len(intervalsX) < 2 or len(intervalsY) < 2:
            raise GridDetectionError("合并重复线条后格网线不足")

        small_x, small_y = self.interval0x, self.interval0y
        large_x, large_y = self.interval1x, self.interval1y
        if small_x == 0:
            small_x, large_x = self._calibrate_intervals(intervalsX)
            small_y, large_y = self._calibrate_intervals(intervalsY)

        large_x = self._refine_large_interval(vertical_lines, small_x, large_x)
        large_y = self._refine_large_interval(horizontal_lines, small_y, large_y)

        x_lines, x_start_small = self.supplement_lines(vertical_lines, self.width, small_x, large_x)
        y_lines, y_start_small = self.supplement_lines(horizontal_lines, self.height, small_y, large_y)

        x_lines = [int(i) for i in x_lines if 0 <= i < self.width]
        y_lines = [int(i) for i in y_lines if 0 <= i < self.height]
        if len(x_lines) < 2 or len(y_lines) < 2:
            raise GridDetectionError("可见区域中没有完整格网")

        if (small_x, small_y, large_x, large_y) != (self.interval0x, self.interval0y, self.interval1x, self.interval1y):
            logger.debug("格距：小格 (%s, %s)，大格 (%s, %s)", small_x, small_y, large_x, large_y)
        self.interval0x, self.interval0y = small_x, small_y
        self.interval1x, self.interval1y = large_x, large_y
        self.vertical_lines, self.vertical_start_small = x_lines, x_start_small
        self.horizontal_lines, self.horizontal_start_small = y_lines, y_start_small

    @staticmethod
    def _calibrate_intervals(intervals):
        # A stray line can split a narrow gap, so prefer recurring gaps with a matching wide gap.
        best_intervals = None
        best_support = 0
        for lower in np.unique(intervals):
            small_gaps = intervals[(intervals >= lower) & (intervals <= lower + 4)]
            if len(small_gaps) <= best_support:
                continue
            small = float(np.mean(small_gaps))
            large_gaps = intervals[(intervals >= 4 * small) & (intervals <= 8 * small)]
            if large_gaps.size:
                best_support = len(small_gaps)
                best_intervals = small, float(np.median(large_gaps))
        if best_intervals is None:
            raise GridDetectionError("未识别到交替排列的大小格间距")
        return best_intervals

    @staticmethod
    def _refine_large_interval(lines, small_interval, large_interval):
        # 墙的两条边相距一个小格。允许两边之间夹有墙砖纹理产生的检测线。
        edge_tolerance = max(2, small_interval / 5)
        edge_distances = lines - lines[:, None]
        left, right = np.nonzero(np.abs(edge_distances - small_interval) <= edge_tolerance)
        centers = np.sort((lines[left] + lines[right]) / 2)

        # 相邻墙中心相距一个大小格周期。跳过缺墙造成的倍距，至少找两段一致的周期。
        period = small_interval + large_interval
        gaps = np.diff(centers)
        periods = gaps[(gaps > small_interval) & (np.abs(gaps - period) <= small_interval)]
        if len(periods) < 2 or np.ptp(periods) > 2 * edge_tolerance:
            return large_interval
        observed_period = float(np.median(periods))
        if abs(observed_period - period) <= 1:
            return large_interval
        return observed_period - small_interval

    def supplement_lines(self, original_lines, img_dim, interval0, interval1):
        start_point = original_lines[0]
        expected_start0, start0 = self.generate_expected_lines(start_point, img_dim, 0, interval0, interval1)
        expected_start1, start1 = self.generate_expected_lines(start_point, img_dim, 1, interval0, interval1)

        mse_small_start = self.calculate_mse(original_lines, expected_start0)
        mse_large_start = self.calculate_mse(original_lines, expected_start1)

        if mse_small_start < mse_large_start:
            return expected_start0, start0
        else:
            return expected_start1, start1

    def generate_expected_lines(self, start_point, img_dim, start_index, small_interval, large_interval):
        if not all(np.isfinite(value) and value > 0 for value in (small_interval, large_interval)):
            raise GridDetectionError("格网间距必须为正数且有限")
        intervals = [small_interval, large_interval]
        lines = [start_point]

        # 往后生成线条，直到超出图像尺寸
        flag = 1 - start_index
        while lines[-1] < img_dim + small_interval:
            next_line = lines[-1] + intervals[flag]
            if next_line < img_dim + small_interval:
                lines.append(next_line)
            else:
                break
            flag = 1 - flag

        # 在开始位置向前生成线条，直到达到0
        curr_start = start_point
        while curr_start >= - small_interval:
            curr_start -= intervals[start_index]
            if curr_start >= - small_interval:
                lines.insert(0, curr_start)
            else:
                break
            start_index = 1 - start_index

        negative_count = len([i for i in lines if i < 0])
        if negative_count % 2 == 1:
            start_index = 1 - start_index

        return lines, start_index

    def calculate_mse(self, original, expected):
        mse_values = []
        for value in original:
            closest_val = min(expected, key=lambda x: abs(x - value))
            mse_values.append((value - closest_val) ** 2)
        return np.mean(mse_values)

