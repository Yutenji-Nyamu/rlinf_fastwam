"""Estimate a left grasp pose solely from a clean reset head RGB and calibration."""
import numpy as np
if __package__:
    from .vision107 import on_plane
    from .vision108 import ObjectRGB, crop
else:
    from vision107 import on_plane
    from vision108 import ObjectRGB, crop


def silhouette(head, finder):
    patch = crop(head)
    contrast = np.abs(patch.astype(float) - finder.background).max(2)
    fg = contrast > 25.
    if fg.sum() < 600:
        fg = contrast > 13.
    fg &= np.arange(fg.shape[1]) >= finder.hand_edge[:, None]
    return fg


def tabletop_points(mask, camera, z=.741):
    rows, cols = np.where(mask)
    uv = np.array([cols + .5, rows + 112.5, np.ones(len(rows))])
    intr = np.asarray(camera["intrinsic_K"])
    ext = np.asarray(camera["extrinsic_cv"])[:3]
    inv = np.linalg.inv(ext[:, :3])
    rays = inv @ np.linalg.inv(intr) @ uv
    eye = -inv @ ext[:, 3]
    return (eye[:2, None] + rays[:2] * ((z - eye[2]) / rays[2])).T


def short_axis(points):
    # 1 degree grid. Exclude the outermost 1% of points along each direction.
    theta = np.radians(np.arange(180))
    normals = np.array([np.cos(theta), np.sin(theta)])
    q = points[::3] @ normals
    widths = np.percentile(q, 99, axis=0) - np.percentile(q, 1, axis=0)
    axis = np.argmin(widths * np.roll(widths, 90)) % 90
    if widths[axis] < widths[axis+90]:
        axis += 90
    return (axis + 90) % 180


def tcp_pose(xy, height_m, angle):
    """Approach vertically, close along the short axis, prefer yaw near 135 degrees."""
    theta = np.deg2rad((float(angle) - 45) % 180 - 45) * .5
    c, s = np.cos(theta) / np.sqrt(2), np.sin(theta) / np.sqrt(2)
    return np.r_[xy, height_m, c, -s, c, s]


def components(mask):
    """Centroids of four-connected color patches, largest first."""
    pixels = set(zip(*np.where(mask)))
    out = []
    while pixels:
        todo = [pixels.pop()]
        obj = []
        while todo:
            y, x = todo.pop()
            obj.append((y, x))
            for neighbor in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if neighbor in pixels:
                    pixels.remove(neighbor)
                    todo.append(neighbor)
        if len(obj) >= 25:
            pts = np.array(obj)
            out.append((len(obj), pts[:, 1].mean(), pts[:, 0].mean()))
    return sorted(out, reverse=True)


def tile_contact(head, camera):
    """Use the top face on the multicolored cube, not the projected side walls."""
    r, g, b = crop(head).astype(float).transpose(2, 0, 1)
    red_mask = (r > 150) & (g < 75) & (b < 75)
    green_mask = (g > 100) & (g - r > 30) & (g - b > 10)
    if red_mask.sum() < 100 or green_mask.sum() < 100:
        return None
    red = components(red_mask)
    green = components(green_mask)
    if not red or not green:
        return None

    def tile(blob):
        _, x, y = blob
        return on_plane([x + .5, y + 112.5], camera, .807)[:2]

    if green[0][0] >= 80:
        center = tile(green[0])
        offsets = np.array([tile(k) - center for k in red])
        distance = np.linalg.norm(offsets, axis=1)
        adjacent = offsets[(distance > .018) & (distance < .027)]
        if not len(adjacent):
            return None
        a = np.arctan2(adjacent[:, 1], adjacent[:, 0])
        # Four-fold symmetry. Adjacent red tiles differ by multiples of 90 degrees.
        angle = (np.rad2deg(np.angle(np.mean(np.exp(4j * a)))) / 4) % 90
    else:
        # If the center is covered, the two visible bottom-row tiles give the pitch.
        cyan = components((b > 120) & (g > 120) & (g-r > 40) & (abs(g-b) < 15))
        if not cyan:
            return None
        a = tile(red[0])
        step = tile(cyan[0]) - a
        center = a + np.array([-step[1], step[0]])
        angle = np.rad2deg(np.arctan2(step[1], step[0])) % 90
    return center, .775, angle + 90


def dark_profile(head, finder):
    patch = crop(head)
    fg = silhouette(head, finder)
    dark = (patch.max(-1) < 132) & fg
    if dark.sum() < 300 or dark.sum() < fg.sum() * .58:
        return None
    r, _, b = patch[dark].astype(float).mean(0)
    # Class-dependent grasp height in metres, half-widths in mm, superellipse power.
    if r < 70:
        return dark, .749, 35, 48, 8
    if r < 90 and abs(r-b) < 8:
        if dark.sum() > 1250:
            return dark, .759, 38, 60, 2
        return dark, .763, 23, 38, 2
    return None


def contour(mask, finder):
    boundary = np.zeros_like(mask)
    ys = np.flatnonzero(mask.any(1))
    xs = np.flatnonzero(mask.any(0))
    boundary[ys, mask.argmax(1)[ys]] = True
    boundary[ys, mask.shape[1]-1-mask[:, ::-1].argmax(1)[ys]] = True
    boundary[mask.argmax(0)[xs], xs] = True
    boundary[mask.shape[0]-1-mask[::-1].argmax(0)[xs], xs] = True
    # Discard apparent edges created by the camera crop or left gripper.
    edge = np.max(np.stack([np.roll(finder.hand_edge, d) for d in range(-2, 3)]), axis=0)
    boundary &= np.arange(mask.shape[1]) >= edge[:, None] + 3
    boundary[-2:] = False
    return boundary


def dark_contact(head, camera, finder):
    """Fit a partial ellipse or rounded rectangle to the visible external contour."""
    spec = dark_profile(head, finder)
    if spec is None:
        return None
    mask, z, a, b, power = spec
    ring = contour(mask, finder)
    if ring.sum() < 25:
        return None
    pts = tabletop_points(ring, camera, z) * 1000
    base = finder.locate(head, camera) * 1000

    def search(center, offsets, angles):
        xx, yy, aa = np.meshgrid(offsets, offsets, angles)
        dx = (center[0] + xx.ravel())[:, None] - pts[:, 0]
        dy = (center[1] + yy.ravel())[:, None] - pts[:, 1]
        r = np.deg2rad(aa.ravel())[:, None]
        u = np.abs(dx * np.cos(r) + dy * np.sin(r)) / a
        v = np.abs(dy * np.cos(r) - dx * np.sin(r)) / b
        radius = (u**power + v**power)**(1 / power)
        loss = np.mean(np.minimum(.25, np.abs(radius - 1.)), axis=1)
        loss += .0009 * np.hypot(base[0] - center[0] - xx.ravel(), base[1] - center[1] - yy.ravel())
        i = np.argmin(loss)
        return center + np.array([xx.ravel()[i], yy.ravel()[i]]), aa.ravel()[i]

    center, angle = search(base, np.arange(-24, 25, 6), np.arange(0, 180, 6))
    center, angle = search(center, np.arange(-4, 5, 2), angle + np.arange(-6, 7, 2))
    return center * .001, z, angle


def grasp_pose(head, camera, finder, version=3):
    """Return [x,y,z,w,qx,qy,qz] in world coordinates. No simulator state required."""
    candidate = dark_contact(head, camera, finder) if version >= 3 else None
    if candidate is None and version >= 2:
        candidate = tile_contact(head, camera)
    if candidate is None:
        axis = short_axis(tabletop_points(silhouette(head, finder), camera))
        candidate = finder.locate(head, camera), .759, axis
    return tcp_pose(*candidate)
