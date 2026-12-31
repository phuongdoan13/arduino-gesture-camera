"""Draw any hand pose as a 48x48 picture, and remember new poses."""
import json
import math

import cv2
import numpy as np

SIZE = 48           # picture width and height on the Arduino screen
ZOOM = 8            # draw this much larger, then shrink for clean edges
SAME_POSE = 0.22    # poses closer than this count as the same gesture
FINGERS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
PALM = [0, 1, 5, 9, 13, 17]


def to_points(result, width, height):
    """Landmarks of each hand as (x, y, depth) arrays, mirrored like the video window."""
    hands = [np.array([((1 - p.x) * width, p.y * height, p.z * width) for p in hand])
             for hand in result.hand_landmarks]
    return sorted(hands, key=lambda h: h[:, 0].mean())


def in_view(result):
    return all(0 <= p.x <= 1 and 0 <= p.y <= 1 for hand in result.hand_landmarks for p in hand)


def features(hands):
    """Describe a pose regardless of where the hand is or how big it looks."""
    points = np.concatenate([h[:, :2] for h in hands])
    points = points - points.mean(axis=0)
    return points / max(math.sqrt((points ** 2).sum(axis=1).mean()), 1e-6)


def distance(a, b):
    if a.shape != b.shape:
        return math.inf
    return math.sqrt(((a - b) ** 2).sum(axis=1).mean())


def mirrored(pose):
    """The same pose made with the other hand."""
    flipped = pose * (-1, 1)
    return flipped if len(pose) == 21 else np.concatenate([flipped[21:], flipped[:21]])


def draw(hands):
    """Return a SIZE x SIZE array of 0/1 pixels."""
    points = np.concatenate([h[:, :2] for h in hands])
    low, high = points.min(axis=0), points.max(axis=0)
    margin = 4
    scale = (SIZE - 2 * margin) / max((high - low).max(), 1)
    offset = SIZE / 2 - (low + high) / 2 * scale
    canvas = np.zeros((SIZE * ZOOM, SIZE * ZOOM), np.uint8)

    def stroke(path, width, color):
        path = np.round(np.array(path) * ZOOM).astype(np.int32)
        cv2.polylines(canvas, [path], False, color, max(1, round(width * ZOOM)))
        for x, y in path:
            cv2.circle(canvas, (int(x), int(y)), round(width * ZOOM / 2), color, -1)

    for hand in sorted(hands, key=lambda h: -h[:, 2].mean()):  # farthest hand first
        xy = hand[:, :2] * scale + offset
        palm_size = max(math.dist(xy[0], xy[9]), math.dist(xy[5], xy[17]))
        width = min(max(palm_size * 0.24, 2.5), 6.5)
        gap = 1.2

        def draw_palm():
            outline = np.round(xy[PALM] * ZOOM).astype(np.int32)
            hull = cv2.convexHull(outline)
            cv2.polylines(canvas, [hull], True, 0, round((width + 2 * gap) * ZOOM))
            cv2.fillPoly(canvas, [hull], 255)
            cv2.polylines(canvas, [hull], True, 255, round(width * ZOOM))

        def draw_finger(finger):
            path = xy[list(finger)]
            curled = math.dist(path[3], xy[0]) < 1.1 * math.dist(path[1], xy[0])
            stroke(path if curled else path[1:], width + 2 * gap, 0)
            stroke(path, width, 255)

        palm_depth = hand[PALM, 2].mean()
        order = sorted(FINGERS, key=lambda f: -hand[list(f[1:]), 2].mean())
        behind = [f for f in order if hand[list(f[1:]), 2].mean() > palm_depth]
        for finger in behind:
            draw_finger(finger)
        draw_palm()
        for finger in order:
            if finger not in behind:
                draw_finger(finger)

    small = cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return (small >= 128).astype(np.uint8)


def to_bytes(picture):
    """Pack pixels the way the screen wants them: rows of 8 pixels, lowest bit on top."""
    return np.packbits(picture.reshape(SIZE // 8, 8, SIZE), axis=1, bitorder="little").tobytes()


class Memory:
    """New gestures, saved in a JSON file so they are still known next time."""

    def __init__(self, path):
        self.path = path
        self.items = {}
        if path.exists():
            for item in json.loads(path.read_text()):
                self.items[item["id"]] = {"name": item["name"], "pose": np.array(item["pose"]),
                                          "picture": bytes.fromhex(item["picture"])}

    def save(self):
        data = [{"id": key, "name": item["name"], "pose": item["pose"].round(4).tolist(),
                 "picture": item["picture"].hex()} for key, item in self.items.items()]
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data))
        temporary.replace(self.path)

    def find(self, pose):
        """Id of the closest known gesture made with either hand, or None."""
        best, best_distance = None, SAME_POSE
        for key, item in self.items.items():
            d = min(distance(pose, item["pose"]), distance(mirrored(pose), item["pose"]))
            if d < best_distance:
                best, best_distance = key, d
        return best

    def add(self, pose, picture):
        key = max(self.items, default=0) + 1
        self.items[key] = {"name": f"GESTURE {key}", "pose": pose, "picture": picture}
        self.save()
        return key

    def rename(self, key, name):
        self.items[key]["name"] = name
        self.save()

    def forget(self, key):
        del self.items[key]
        self.save()
