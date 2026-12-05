
#!/usr/bin/env python3

import argparse
import html
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path as RosPath
from visualization_msgs.msg import Marker, MarkerArray


def esc(text):
    return html.escape(str(text), quote=True)


def svg_head():
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="660" viewBox="0 0 1100 660">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>',
        '  .up { font: 700 23px sans-serif; fill: #1f2937; }',
        '  .sub { font: 700 18px sans-serif; fill: #1f2937; }',
        '  .small { font: 14px sans-serif; fill: #374151; }',
        '  .axis { font: 13px sans-serif; fill: #4b5563; }',
        '</style>',
    ]


def map_dims(map_msg):
    info = map_msg.info
    return info.width * info.resolution, info.height * info.resolution


def to_screen(x, y, map_msg, left, top, scale):
    info = map_msg.info
    _, height_m = map_dims(map_msg)
    sx = left + (x - info.origin.position.x) * scale
    sy = top + (height_m - (y - info.origin.position.y)) * scale
    return sx, sy


def draw_axes(out, map_msg, left, top, scale):
    width_m, height_m = map_dims(map_msg)
    width_px = width_m * scale
    height_px = height_m * scale

    out.append(
        f'<rect x="{left}" y="{top}" width="{width_px}" height="{height_px}" '
        f'fill="none" stroke="#111827" stroke-width="1.2"/>'
    )

    # Numbered ticks, with no axis titles.
    for x in range(int(width_m) + 1):
        sx = left + x * scale
        out.append(
            f'<line x1="{sx}" y1="{top + height_px}" x2="{sx}" '
            f'y2="{top + height_px + 6}" stroke="#374151" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{sx - 4}" y="{top + height_px + 22}" class="axis">{x}</text>'
        )

    for y in range(int(height_m) + 1):
        sy = top + (height_m - y) * scale
        out.append(
            f'<line x1="{left - 6}" y1="{sy}" x2="{left}" '
            f'y2="{sy}" stroke="#374151" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{left - 26}" y="{sy + 4}" class="axis">{y}</text>'
        )


def draw_occupied(out, map_msg, left, top, scale, fill):
    info = map_msg.info
    grid = np.array(map_msg.data, dtype=np.int16).reshape(
        (info.height, info.width)
    )
    cell_px = info.resolution * scale

    for row in range(info.height):
        for col in range(info.width):
            if grid[row, col] != 0:
                sx = left + col * cell_px
                sy = top + (info.height - row - 1) * cell_px
                out.append(
                    f'<rect x="{sx:.2f}" y="{sy:.2f}" width="{cell_px:.2f}" '
                    f'height="{cell_px:.2f}" fill="{fill}" stroke="none"/>'
                )


def draw_start_goal(out, map_msg, start, goal, left, top, scale):
    sx, sy = to_screen(
        start.pose.position.x, start.pose.position.y,
        map_msg, left, top, scale
    )
    gx, gy = to_screen(
        goal.pose.position.x, goal.pose.position.y,
        map_msg, left, top, scale
    )

    out.append(
        f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="7" '
        f'fill="#16a34a" stroke="#14532d" stroke-width="2"/>'
    )
    out.append(
        f'<text x="{sx + 10:.1f}" y="{sy - 10:.1f}" class="small">Start</text>'
    )

    out.append(
        f'<circle cx="{gx:.1f}" cy="{gy:.1f}" r="7" '
        f'fill="#dc2626" stroke="#7f1d1d" stroke-width="2"/>'
    )
    out.append(
        f'<text x="{gx + 10:.1f}" y="{gy - 10:.1f}" class="small">Goal</text>'
    )


def render_roadmap(
    layout, seed, cspace, start, goal,
    roadmap, planned_path, status, outdir
):
    # Graph shifted 30 pixels left.
    left, top, scale = 120, 116, 70
    width, height = 560, 420

    out = svg_head()  # No figure title.

    out.append(
        f'<rect x="{left}" y="{top}" width="{width}" '
        f'height="{height}" fill="#ffffff"/>'
    )

    draw_occupied(out, cspace, left, top, scale, '#e8c5c7')
    draw_axes(out, cspace, left, top, scale)

    nodes_marker = next(
        (m for m in roadmap.markers if m.type == Marker.POINTS),
        None
    )
    edges_marker = next(
        (m for m in roadmap.markers if m.type == Marker.LINE_LIST),
        None
    )

    pairs = []
    if edges_marker is not None:
        pts = edges_marker.points
        pairs = [
            (pts[i], pts[i + 1])
            for i in range(0, len(pts) - 1, 2)
        ]

    # Limit visible edges only; counts still represent all accepted edges.
    display_max = 2200
    stride = max(
        1, (len(pairs) + display_max - 1) // display_max
    )
    display = pairs[::stride]

    out.append(
        '<g fill="none" stroke="#3b9c9b" '
        'stroke-opacity="0.23" stroke-width="1.2">'
    )

    for p1, p2 in display:
        x1, y1 = to_screen(
            p1.x, p1.y, cspace, left, top, scale
        )
        x2, y2 = to_screen(
            p2.x, p2.y, cspace, left, top, scale
        )
        out.append(
            f'<path d="M{x1:.1f},{y1:.1f} L{x2:.1f},{y2:.1f}"/>'
        )

    out.append('</g>')

    # Draw PRM nodes.
    node_count = 0

    if nodes_marker is not None:
        node_count = len(nodes_marker.points)
        out.append('<g fill="#275d8a" fill-opacity="0.75">')

        for point in nodes_marker.points:
            x, y = to_screen(
                point.x, point.y, cspace, left, top, scale
            )
            out.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.1"/>'
            )

        out.append('</g>')

    # Draw selected A* path after successful execution.
    route_len = 0.0
    route_count = 0

    if (
        status == 'completed'
        and planned_path is not None
        and planned_path.poses
    ):
        path_pts = [
            pose.pose.position
            for pose in planned_path.poses
        ]
        route_count = len(path_pts)

        route_len = sum(
            math.dist((a.x, a.y), (b.x, b.y))
            for a, b in zip(path_pts, path_pts[1:])
        )

        screen_pts = [
            to_screen(p.x, p.y, cspace, left, top, scale)
            for p in path_pts
        ]

        d = ' '.join(
            ('M' if i == 0 else 'L') + f'{x:.1f},{y:.1f}'
            for i, (x, y) in enumerate(screen_pts)
        )

        out.append(
            f'<path d="{d}" fill="none" stroke="#f09327" '
            f'stroke-width="3" stroke-linejoin="round" '
            f'stroke-linecap="round"/>'
        )

    draw_start_goal(
        out, cspace, start, goal, left, top, scale
    )

    pairs_considered = node_count * (node_count - 1) // 2

    # Roadmap summary.
    out.extend([
        

        f'<text x="700" y="140" class="up">'
        f'Layout: {esc(layout)}, Seed: {seed}</text>',

        '<text x="700" y="185" class="sub">Roadmap summary</text>',

        f'<text x="700" y="210" class="small">'
        f'Status: {esc(status)}</text>',

        f'<text x="700" y="235" class="small">'
        f'Roadmap Nodes: {node_count:,}</text>',

        f'<text x="700" y="260" class="small">'
        f'Edges Considered: {pairs_considered:,}</text>',

        f'<text x="700" y="285" class="small">'
        f'Edges Accepted: {len(pairs):,}</text>',

        '<text x="700" y="335" class="sub">A* route</text>',
    ])

    # Legend symbols and labels aligned.
    out.extend([
        '<circle cx="711" cy="450" r="5" fill="#275d8a"/>',
        '<text x="731" y="455" class="small">Sampled free nodes</text>',

        '<path d="M700 480 H723" stroke="#3b9c9b" stroke-width="2"/>',
        '<text x="731" y="485" class="small">Accepted Edges</text>',

        '<path d="M700 510 H723" stroke="#f09327" stroke-width="3"/>',
        '<text x="731" y="515" class="small">Selected Path</text>',

        '<circle cx="711" cy="540" r="6" fill="#16a34a" '
        'stroke="#14532d" stroke-width="1.5"/>',
        '<text x="731" y="545" class="small">Start</text>',

        '<circle cx="711" cy="570" r="6" fill="#dc2626" '
        'stroke="#7f1d1d" stroke-width="1.5"/>',
        '<text x="731" y="575" class="small">Goal</text>',
    ])

    # Route result. Use extend() for two separate strings.
    if status == 'completed' and route_count > 0:
        out.extend([
            f'<text x="700" y="375" class="small">'
            f'Waypoint Count: {route_count}</text>',

            f'<text x="700" y="400" class="small">'
            f'Path Length: {route_len:.3f} m</text>',
        ])
    else:
        out.append(
            '<text x="700" y="385" class="small">'
            'No completed route to display.</text>'
        )

    out.append('</svg>')

    dest = outdir / f'{layout}_seed{seed}_roadmap_path.svg'
    dest.write_text('\n'.join(out), encoding='utf-8')
    return dest


class Capture(Node):
    def __init__(self, layout, seed, output):
        super().__init__('hw02_figure_capture')

        self.layout = layout
        self.seed = seed
        self.output = output

        self.cspace = None
        self.start = None
        self.goal = None
        self.roadmap = None
        self.path = None
        self.status = None

        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL
        )

        topics = [
            ('/hw02/cspace', OccupancyGrid, 'cspace'),
            ('/hw02/start', PoseStamped, 'start'),
            ('/hw02/goal', PoseStamped, 'goal'),
            ('/hw02/roadmap', MarkerArray, 'roadmap'),
            ('/hw02/planned_path', RosPath, 'path'),
            ('/hw02/planner_status', String, 'status'),
        ]

        for topic, kind, key in topics:
            def callback(msg, key=key):
                setattr(
                    self, key,
                    msg.data if key == 'status' else msg
                )

            self.create_subscription(
                kind, topic, callback, qos
            )

    def ready_to_save(self):
        required = {
            'cspace': self.cspace,
            'start': self.start,
            'goal': self.goal,
            'roadmap': self.roadmap,
        }

        if self.status == 'completed':
            required['planned_path'] = self.path

        missing = [
            name for name, value in required.items()
            if value is None
        ]

        terminal = self.status in (
            'completed',
            'no_path_found',
            'failed'
        )

        if terminal:
            state = tuple(missing)
            if state != getattr(self, '_last_missing', None):
                self.get_logger().warning(
                    f'Status: {self.status}; '
                    f'Missing topics: {missing}'
                )
                self._last_missing = state

        return terminal and not missing

    def save(self):
        self.output.mkdir(parents=True, exist_ok=True)

        figure = render_roadmap(
            self.layout,
            self.seed,
            self.cspace,
            self.start,
            self.goal,
            self.roadmap,
            self.path,
            self.status,
            self.output
        )

        self.get_logger().info(f'Saved {figure}')


def main():
    ap = argparse.ArgumentParser(
        description='Capture HW02 roadmap/path figure as SVG.'
    )

    ap.add_argument(
        '--layout',
        required=True,
        choices=('wide', 'mixed', 'blocked')
    )

    ap.add_argument(
        '--seed',
        required=True,
        type=int
    )

    ap.add_argument(
        '--out',
        default='/workspace/repo/assignments/hw02/my_solution/figures'
    )

    ap.add_argument(
        '--timeout',
        type=float,
        default=300.0,
        help='wall seconds'
    )

    args = ap.parse_args()

    rclpy.init()

    node = Capture(
        args.layout,
        args.seed,
        Path(args.out)
    )

    node.get_logger().info(
        'Start the planner after this recorder. '
        'Listening for roadmap, path and terminal status...'
    )

    limit = time.monotonic() + args.timeout

    try:
        while rclpy.ok() and time.monotonic() < limit:
            rclpy.spin_once(node, timeout_sec=0.1)

            if node.ready_to_save():
                node.save()
                return

        raise SystemExit(
            'Capture timed out; check planner/status publishers and retry.'
        )

    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
