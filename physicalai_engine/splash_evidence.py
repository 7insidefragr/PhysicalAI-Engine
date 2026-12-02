"""Score sparse annotations in the camera image. Unlabelled pixels carry no labels."""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .detail import AXES, PITCH, SHAPE


def polygon_mask(polygon, size):
    canvas = Image.new("1", size)
    if polygon:
        points = np.asarray(polygon, float)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 3
            or not np.isfinite(points).all()
            or (points < 0).any()
            or (points >= np.array(size)).any()
        ):
            raise ValueError("Annotation polygon must lie inside the image")
        ImageDraw.Draw(canvas).polygon([tuple(p) for p in points], fill=1)
    return np.array(canvas, dtype=bool)


class Camera:
    """Local affine camera fitted to independent dry-frame block landmarks."""

    def __init__(self, reference, expected_times):
        x0, y0, x1, y1 = reference["crop"]
        self.size = (x1 - x0, y1 - y0)
        world, image = zip(*reference["anchors"])
        design = np.column_stack((world, np.ones(len(world))))
        matrix, _, rank, _ = np.linalg.lstsq(design, image, rcond=None)
        if rank < 4 or not np.isfinite(matrix).all():
            raise ValueError("Camera landmarks do not span 3-D")
        self.fit_rms = float(np.sqrt(np.mean(np.sum((design @ matrix - image) ** 2, axis=1))))
        self.check_rms = None
        if reference["registration"] == "verified":
            checks = reference.get("check_anchors", [])
            if len(checks) < 3:
                raise ValueError("Verified registration needs independent image checkpoints")
            coords, pixels = (np.asarray(a, float) for a in zip(*checks))
            if (
                len(set(map(tuple, coords))) != len(coords)
                or set(map(tuple, coords)) & set(map(tuple, world))
                or np.linalg.matrix_rank(pixels - pixels.mean(axis=0)) < 2
            ):
                raise ValueError("Use independent, non-collinear camera checkpoints")
            residuals = np.linalg.norm(coords @ matrix[:3] + matrix[3] - pixels, axis=1)
            self.check_rms = float(np.sqrt(np.mean(residuals**2)))
            tolerance = float(reference["max_check_error_px"])
            if not (np.isfinite(tolerance) and 0 < tolerance and np.all(residuals <= tolerance)):
                raise ValueError("Camera checkpoint error exceeds declared tolerance")
        self.matrix = matrix
        xx, yy, zz = np.meshgrid(*AXES, indexing="ij")
        uv = np.rint(np.stack((xx, yy, zz), axis=-1) @ matrix[:3] + matrix[3]).astype(int)
        self.inside = ((uv >= 0) & (uv < self.size)).all(axis=-1)
        self.pixel = uv[..., 1] * self.size[0] + uv[..., 0]
        # Rasterize a projected voxel's convex footprint, then stamp it at all wet centres.
        from scipy.spatial import ConvexHull

        corners = (np.array(list(np.ndindex(2, 2, 2))) - 0.5) * PITCH @ matrix[:3]
        half = np.ceil(abs(corners).max(axis=0)).astype(int)
        hull = corners[ConvexHull(corners).vertices] + half
        self.footprint = polygon_mask(hull.tolist(), tuple(2 * half + 1))
        self.labels = {}
        for annotation in reference["frames"]:
            delta = np.abs(expected_times - annotation["time_s"])
            index = int(delta.argmin())
            if delta[index] > reference["time_tolerance"]:
                continue
            if index in self.labels:
                raise ValueError("Multiple observations assigned to the same simulation time")
            unknown = np.zeros(self.size[::-1], bool)
            for poly in annotation["unknown"]:
                unknown |= polygon_mask(poly, self.size)
            labels = {
                k: polygon_mask(annotation[k], self.size) & ~unknown
                for k in ("base", "tongue", "droplet", "gap")
            }
            self.labels[index] = (annotation, labels, unknown)

    def project(self, wet):
        if wet.shape != SHAPE:
            raise ValueError("Unexpected occupancy grid")
        pixels = np.zeros(self.size[::-1], bool)
        pixels.ravel()[self.pixel[wet & self.inside]] = True
        return ndimage.binary_dilation(pixels, structure=self.footprint)


def score_image(mask, labels, unknown):
    """Score projected support; use visible paths only for a positive bridge detection."""

    def fraction(region, foreground):
        return float(np.mean(foreground[region])) if region.any() else None

    def attached(wet):
        components, _ = ndimage.label(wet, structure=np.ones((3, 3)))
        roots = np.unique(components[labels["base"] & wet])
        return np.isin(components, roots[roots > 0]) if len(roots) else np.zeros_like(wet)

    visible = mask & ~unknown
    attached_visible = attached(visible)
    tongue = fraction(labels["tongue"], attached_visible)
    support = fraction(labels["tongue"], visible)
    drop = fraction(labels["droplet"], visible)
    gap = fraction(labels["gap"], visible)
    bridge = None
    # If a labelled droplet disappears, recall records it separately. Paths through
    # occlusions cannot establish either a bridge or its absence.
    if labels["base"].any() and drop is not None and gap is not None:
        bridge = fraction(labels["droplet"], attached_visible)
        through_unknown = attached(mask | unknown)
        if np.any(labels["droplet"] & visible & through_unknown & ~attached_visible):
            bridge = None
    if tongue is not None and np.any(
        labels["tongue"] & visible & attached(mask | unknown) & ~attached_visible
    ):
        tongue = None
    if not labels["base"].any():
        tongue = None
    return dict(
        tongue_recall=tongue,
        visible_tongue_support=support,
        bridge=bridge,
        gap_fill=gap,
        droplet_recall=drop,
    )
