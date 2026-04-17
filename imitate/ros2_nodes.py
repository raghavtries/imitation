# ros2 version of collection. sim node publishes topics, expert node commands, recorder node logs csvs
# needs rclpy (ros2 humble+). same csv layout as collect.py so rest of pipeline unchanged
# run: python3 -m imitate.ros2_nodes --out data/raw/ros --episodes 10
import argparse
from pathlib import Path

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray
except ImportError:
    rclpy = None

import numpy as np

from .env import JS_HZ, PushEnv
from .expert import Expert
from .topics import JOINTS, Recorder


def stamp_of(msg):
    return msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec


def to_stamp(node, t):
    s = node.get_clock().now().to_msg()
    s.sec, s.nanosec = int(t), int((t % 1) * 1e9)
    return s


if rclpy is not None:

    class SimNode(Node):
        def __init__(self, seed, cam_drop):
            super().__init__("push_sim")
            self.env = PushEnv(cam_drop=cam_drop, seed=seed)
            self.env.reset(seed=seed)
            self.js_pub = self.create_publisher(JointState, "/joint_states", 50)
            self.obj_pub = self.create_publisher(PoseStamped, "/object_pose", 10)
            self.create_subscription(Float64MultiArray, "/cmd", self.on_cmd, 10)
            self.js_every = int(round(1 / JS_HZ / self.env.m.opt.timestep))
            self.tick = 0
            self.cmd = self.env.q()

        def on_cmd(self, msg):
            self.cmd = np.array(msg.data)
            self.env.step(self.cmd, self.on_substep)
            for stamp, pose in self.env.camera():
                m = PoseStamped()
                m.header.stamp = to_stamp(self, stamp)
                m.header.frame_id = "table"
                m.pose.position.x, m.pose.position.y = float(pose[0]), float(pose[1])
                m.pose.orientation.z, m.pose.orientation.w = float(np.sin(pose[2] / 2)), float(np.cos(pose[2] / 2))
                self.obj_pub.publish(m)

        def on_substep(self, e):
            self.tick += 1
            if self.tick % self.js_every:
                return
            m = JointState()
            m.header.stamp = to_stamp(self, e.t)
            m.name = JOINTS
            m.position, m.velocity = e.q().tolist(), e.dq().tolist()
            self.js_pub.publish(m)

    class ExpertNode(Node):
        def __init__(self, sim, noise, max_steps=240):
            super().__init__("push_expert")
            self.sim, self.ex, self.steps, self.max_steps = sim, Expert(noise=noise), 0, max_steps
            self.pub = self.create_publisher(Float64MultiArray, "/cmd", 10)
            self.done = False

        def step(self):
            if self.done:
                return
            q_cmd = self.ex.act(self.sim.env)
            self.pub.publish(Float64MultiArray(data=q_cmd.tolist()))
            self.steps += 1
            self.done = self.steps >= self.max_steps or self.sim.env.success()

    class RecorderNode(Node):
        def __init__(self, ep_dir, sim):
            super().__init__("push_recorder")
            self.rec, self.sim = Recorder(ep_dir), sim
            self.create_subscription(JointState, "/joint_states", self.on_js, 100)
            self.create_subscription(PoseStamped, "/object_pose", self.on_obj, 20)
            self.create_subscription(Float64MultiArray, "/cmd", self.on_cmd, 20)

        def on_js(self, m):
            self.rec.write("joint_states", [stamp_of(m), *m.position, *m.velocity])

        def on_obj(self, m):
            yaw = 2 * np.arctan2(m.pose.orientation.z, m.pose.orientation.w)
            self.rec.write("object_pose", [stamp_of(m), self.sim.env.t, m.pose.position.x, m.pose.position.y, yaw])

        def on_cmd(self, m):
            self.rec.write("action", [self.sim.env.t, *m.data])


def run(out, episodes, noise, cam_drop):
    rclpy.init()
    for i in range(episodes):
        sim = SimNode(seed=i, cam_drop=cam_drop)
        rec = RecorderNode(Path(out) / f"ep_{i:06d}", sim)
        ex = ExpertNode(sim, noise)
        exe = MultiThreadedExecutor()
        for n in (sim, rec, ex):
            exe.add_node(n)
        while not ex.done:
            ex.step()
            exe.spin_once(timeout_sec=0.01)
        for _ in range(20):
            exe.spin_once(timeout_sec=0.005)
        rec.rec.close(dict(seed=i, goal=sim.env.goal.tolist(), success=bool(sim.env.success()), steps=ex.steps,
                           expert_noise=noise, cam_drop=cam_drop, source="ros2"))
        for n in (sim, rec, ex):
            n.destroy_node()
    rclpy.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/ros")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--cam_drop", type=float, default=0.05)
    a = ap.parse_args()
    if rclpy is None:
        raise SystemExit("rclpy not found. source a ros2 install, or use python3 -m imitate.collect")
    run(a.out, a.episodes, a.noise, a.cam_drop)


if __name__ == "__main__":
    main()
