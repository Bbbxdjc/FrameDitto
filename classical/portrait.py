import json

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from scipy.spatial import Delaunay, QhullError


LIP_ROWS = ("outer_upper", "inner_upper", "inner_lower", "outer_lower")


def load_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def write_landmarks(path, size, corners, rows):
    data = {"size": list(size), "corners": corners, **rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


class Portrait:
    def __init__(self, image, landmarks, max_open):
        if list(image.size) != landmarks["size"]:
            raise ValueError("Landmark size must match the oriented input image.")
        if not np.isfinite(max_open) or not 0 < max_open <= 0.5:
            raise ValueError("Maximum opening must be > 0 and <= 0.5 of mouth width.")

        corners = np.asarray(landmarks["corners"], dtype=float)
        rows = [np.asarray(landmarks[name], dtype=float) for name in LIP_ROWS]
        if corners.shape != (2, 2) or any(row.shape != (3, 2) for row in rows):
            raise ValueError("Mark two corners and three points per lip row.")
        contours = np.array([[corners[0], *row, corners[1]] for row in rows])
        if not np.isfinite(contours).all() or np.any(np.diff(contours[:, :, 0], axis=1) <= 0):
            raise ValueError("Mark the corners and each lip row from image left to right.")
        low = contours.min(axis=(0, 1))
        high = contours.max(axis=(0, 1))
        if np.any(low < 0) or np.any(high >= image.size):
            raise ValueError("All lip points must lie inside the image.")
        x_samples = np.unique(contours[:, :, 0])
        contour_y = np.array([np.interp(x_samples, row[:, 0], row[:, 1]) for row in contours])
        if np.any(np.diff(contour_y, axis=0) < -0.5):
            raise ValueError("Lip rows must be ordered from outer upper to outer lower.")

        mouth_width = float(corners[1, 0] - corners[0, 0])
        left, top = np.maximum(0, np.floor(low - mouth_width * 0.5)).astype(int)
        right, bottom = np.minimum(
            image.size, np.ceil(high + np.array([0.5, 0.65]) * mouth_width) + 1
        ).astype(int)
        if left >= low[0] or top >= low[1] or right - 1 <= high[0] or bottom - 1 <= high[1]:
            raise ValueError("Leave some surrounding skin around the mouth in the portrait.")

        self.image = image
        self.box = int(left), int(top), int(right), int(bottom)
        self.patch = image.crop(self.box)
        width, height = self.patch.size
        self.lips = contours - [left, top]
        self.displacement = np.zeros_like(self.lips)
        fraction = (contours[:, :, 0] - corners[0, 0]) / mouth_width
        self.displacement[:, :, 1] = (
            np.array([-0.20, -0.20, 0.80, 0.80])[:, None]
            * 4 * fraction * (1 - fraction) * mouth_width * max_open
        )

        anchors = np.array([[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]])
        source = np.vstack((anchors, self.lips.reshape(-1, 2)))
        shifts = np.vstack((np.zeros_like(anchors), self.displacement.reshape(-1, 2)))
        self.points, inverse, counts = np.unique(source, axis=0, return_inverse=True, return_counts=True)
        self.shifts = np.zeros_like(self.points)
        np.add.at(self.shifts, inverse, shifts)
        self.shifts /= counts[:, None]
        try:
            self.triangles = Delaunay(self.points).simplices
        except QhullError as error:
            raise ValueError("Could not triangulate the mouth. Check the landmark positions.") from error
        self._validate_mesh()

    def _validate_mesh(self):
        triangles = self.points[self.triangles]
        shifts = self.shifts[self.triangles]
        for opening in (0.0, 1.0):
            points = triangles + opening * shifts
            edges = points[:, 1:] - points[:, :1]
            areas = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
            if np.any(areas <= 1e-5):
                raise ValueError("Mouth mesh collapses or flips. Correct landmarks or lower --max-open.")
        # Motion is vertical only, so each triangle's signed area is linear in opening.

    def render(self, opening):
        if opening == 0:
            return self.image

        destination = self.points + opening * self.shifts
        patch = self.patch.copy()
        for triangle in self.triangles:
            source = self.points[triangle]
            target = destination[triangle]
            if np.array_equal(source, target):
                continue
            left, top = np.floor(target.min(axis=0)).astype(int)
            right, bottom = np.ceil(target.max(axis=0)).astype(int) + 1
            local = target - [left, top]
            size = int(right - left), int(bottom - top)
            matrix = np.linalg.solve(np.column_stack((local, np.ones(3))), source).T
            # Pillow samples at pixel centers; landmark coordinates refer to array indices.
            matrix[:, 2] += 0.5 - matrix[:, :2].sum(axis=1) * 0.5
            warped = self.patch.transform(
                size, Image.Transform.AFFINE, matrix.ravel(), resample=Image.Resampling.BILINEAR
            )
            mask = Image.new("L", size)
            ImageDraw.Draw(mask).polygon([tuple(point) for point in local], fill=255)
            patch.paste(warped, (int(left), int(top)), mask)

        target_lips = self.lips + opening * self.displacement
        upper, lower = target_lips[1:3]
        inner = np.vstack((upper, lower[-2:0:-1]))
        mouth_mask = Image.new("L", patch.size)
        ImageDraw.Draw(mouth_mask).polygon(
            [tuple(point) for point in inner], fill=min(255, round(opening * 1500))
        )
        patch.paste((37, 17, 23), (0, 0, *patch.size), mouth_mask.filter(ImageFilter.GaussianBlur(0.6)))

        frame = self.image.copy()
        frame.paste(patch, self.box[:2])
        return frame
