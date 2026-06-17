#!/usr/bin/env python3

"""
Node that receives navigation poses in any frame and transforms them to the robot's body frame.

This node:
- Subscribes to {ns}/navigate_to_any_pose for pose commands in any frame
- Transforms the pose to {ns}/body frame using TF
- Publishes to {ns}/navigate_to_pose in body frame for the spot_ros2 driver
"""

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
import tf2_ros
import tf2_geometry_msgs  # Required for PoseStamped transformations
from geometry_msgs.msg import PoseStamped


class NavigateToMapPose(Node):
    """
    Transforms navigation poses from arbitrary frames to the robot's body frame.

    This node acts as a bridge that allows navigation commands to be sent in any
    frame (e.g., map, odom) and automatically transforms them to the body frame
    required by the spot_ros2 driver's navigate_to_pose topic.
    """

    def __init__(self):
        super().__init__('navigate_to_map_pose')

        # Declare parameters
        self.declare_parameter('robot_namespace', 'spot')
        self.declare_parameter('tf_timeout', 2.0)  # seconds

        # Get parameters
        self.robot_ns = self.get_parameter('robot_namespace').value
        self.tf_timeout = self.get_parameter('tf_timeout').value

        # TF setup
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Create subscriber for poses in any frame
        self.pose_subscriber = self.create_subscription(
            PoseStamped,
            f"/{self.robot_ns}/navigate_to_any_pose",
            self.navigate_to_any_pose_callback,
            10
        )

        # Create publisher for poses in body frame
        self.pose_publisher = self.create_publisher(
            PoseStamped,
            f"/{self.robot_ns}/navigate_to_pose",
            10
        )

        self.get_logger().info(
            f"NavigateToMapPose initialized for robot '{self.robot_ns}'\n"
            f"  Subscribing to: /{self.robot_ns}/navigate_to_any_pose\n"
            f"  Publishing to: /{self.robot_ns}/navigate_to_pose"
        )

    def navigate_to_any_pose_callback(self, pose_msg: PoseStamped) -> None:
        """
        Callback for navigation pose commands in any frame.

        Transforms the received pose to the robot's body frame and publishes it
        to the navigate_to_pose topic.

        Args:
            pose_msg: PoseStamped in any frame (e.g., map, odom)
        """
        source_frame = pose_msg.header.frame_id
        target_frame = f"{self.robot_ns}/body"

        # Remove namespace prefix if present in source frame
        if source_frame.startswith(f"{self.robot_ns}/"):
            source_frame_clean = source_frame
        else:
            source_frame_clean = source_frame

        self.get_logger().info(
            f"Received navigate_to_any_pose in frame '{source_frame}'"
        )

        try:
            # Transform pose to body frame
            timeout_duration = Duration(seconds=self.tf_timeout)
            transformed_pose = self.tf_buffer.transform(
                pose_msg,
                target_frame,
                timeout=timeout_duration
            )

            # Preserve the original timestamp for synchronized execution
            # (spot_ros2 uses this for trajectory timing)
            transformed_pose.header.stamp = pose_msg.header.stamp

            # Set frame_id to "body" (without namespace prefix) for spot_ros2 compatibility
            transformed_pose.header.frame_id = "body"

            # Publish transformed pose
            self.pose_publisher.publish(transformed_pose)

            self.get_logger().info(
                f"Transformed pose from '{source_frame}' to 'body' frame and published to navigate_to_pose"
            )

        except (tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as e:
            self.get_logger().error(
                f"Failed to transform pose from '{source_frame}' to '{target_frame}': {e}"
            )


def main(args=None):
    rclpy.init(args=args)

    node = NavigateToMapPose()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
