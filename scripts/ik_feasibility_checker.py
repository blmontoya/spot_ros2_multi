#!/usr/bin/env python3

"""
ROS 2 node that uses PyKDL to check IK feasibility for a given target pose.
This node loads a URDF and uses PyKDL for fast inverse kinematics without MoveIt.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
import sys
import PyKDL as kdl
from urdf_parser_py.urdf import URDF
import kdl_parser_py.urdf as kdl_parser


class IKFeasibilityChecker(Node):
    """
    Node that checks IK feasibility using PyKDL solver directly from URDF.

    This node loads a robot URDF and uses PyKDL to solve inverse kinematics
    to determine if a target pose is reachable. PyKDL is much faster than ikpy.
    """

    def __init__(self):
        super().__init__('ik_feasibility_checker')

        # Parameters
        self.declare_parameter('robot_description', '')
        self.declare_parameter('urdf_path', '')
        self.declare_parameter('base_link', 'body')
        self.declare_parameter('end_effector_link', 'link_wr1')
        self.declare_parameter('max_iterations', 500)
        self.declare_parameter('epsilon', 1e-5)  # Convergence threshold

        robot_description = self.get_parameter('robot_description').value
        urdf_path = self.get_parameter('urdf_path').value
        self.base_link = self.get_parameter('base_link').value
        self.end_effector_link = self.get_parameter('end_effector_link').value
        self.max_iterations = self.get_parameter('max_iterations').value
        self.epsilon = self.get_parameter('epsilon').value

        # Load URDF
        if robot_description:
            self.get_logger().info('Loading URDF from robot_description parameter')
            urdf_string = robot_description
        elif urdf_path:
            self.get_logger().info(f'Loading URDF from file: {urdf_path}')
            with open(urdf_path, 'r') as f:
                urdf_string = f.read()
        else:
            self.get_logger().error('No URDF provided! Set either robot_description or urdf_path parameter.')
            raise ValueError('URDF parameter required')

        self.get_logger().info(f'Base link: {self.base_link}')
        self.get_logger().info(f'End effector link: {self.end_effector_link}')

        # Parse URDF and build KDL tree
        try:
            (ok, self.kdl_tree) = kdl_parser.treeFromString(urdf_string)
            if not ok:
                raise RuntimeError('Failed to parse URDF into KDL tree')

            self.get_logger().info('KDL tree created successfully')

            # Create kinematic chain from base to end effector
            self.chain = self.kdl_tree.getChain(self.base_link, self.end_effector_link)
            self.num_joints = self.chain.getNrOfJoints()

            self.get_logger().info(f'Kinematic chain has {self.num_joints} joints')
            self.get_logger().info(f'Chain has {self.chain.getNrOfSegments()} segments')

            # Create KDL IK solver
            # Using ChainIkSolverPos_LMA (Levenberg-Marquardt)
            self.fk_solver = kdl.ChainFkSolverPos_recursive(self.chain)
            self.ik_vel_solver = kdl.ChainIkSolverVel_pinv(self.chain)
            self.ik_solver = kdl.ChainIkSolverPos_NR_JL(
                self.chain,
                kdl.JntArray(self.num_joints),  # Lower joint limits (will be set from URDF)
                kdl.JntArray(self.num_joints),  # Upper joint limits
                self.fk_solver,
                self.ik_vel_solver,
                self.max_iterations,
                self.epsilon
            )

            # Alternative: Use LMA solver (often faster)
            # self.ik_solver = kdl.ChainIkSolverPos_LMA(self.chain)

            self.get_logger().info('IK solver initialized')

        except Exception as e:
            self.get_logger().error(f'Failed to initialize KDL: {str(e)}')
            raise

        # Subscriber for target poses
        self.pose_sub = self.create_subscription(
            PoseStamped,
            'target_pose',
            self.check_pose_callback,
            10
        )

        # Publisher for feasibility result
        self.feasibility_pub = self.create_publisher(
            Bool,
            'ik_feasibility',
            10
        )

        # Publisher for IK solution (if found)
        self.joint_state_pub = self.create_publisher(
            JointState,
            'ik_solution',
            10
        )

        self.get_logger().info('IK Feasibility Checker node initialized')
        self.get_logger().info('Subscribe to /target_pose to check feasibility')
        self.get_logger().info('Feasibility result published to /ik_feasibility')
        self.get_logger().info('IK solution published to /ik_solution')

    def check_pose_callback(self, target_pose_msg):
        """
        Callback for target pose messages.
        Checks IK feasibility and publishes result.

        Args:
            target_pose_msg: PoseStamped message with the target pose
        """
        self.get_logger().info(f'Received target pose in frame: {target_pose_msg.header.frame_id}')
        self.get_logger().info(f'Position: [{target_pose_msg.pose.position.x:.3f}, '
                             f'{target_pose_msg.pose.position.y:.3f}, '
                             f'{target_pose_msg.pose.position.z:.3f}]')

        # Check IK feasibility
        feasible, joint_positions = self.check_ik_feasibility(target_pose_msg)

        # Publish feasibility result
        feasibility_msg = Bool()
        feasibility_msg.data = feasible
        self.feasibility_pub.publish(feasibility_msg)

        if feasible:
            self.get_logger().info('IK solution found - pose is FEASIBLE')
            if joint_positions is not None:
                # Publish joint state solution
                joint_state_msg = JointState()
                joint_state_msg.header.stamp = self.get_clock().now().to_msg()

                # Get joint names from the chain
                joint_names = []
                for i in range(self.chain.getNrOfSegments()):
                    segment = self.chain.getSegment(i)
                    joint = segment.getJoint()
                    if joint.getType() != kdl.Joint.Fixed:
                        joint_names.append(joint.getName())

                joint_state_msg.name = joint_names
                joint_state_msg.position = joint_positions

                self.joint_state_pub.publish(joint_state_msg)

                # Log solution
                for name, pos in zip(joint_names, joint_positions):
                    self.get_logger().info(f'  {name}: {pos:.4f} rad ({pos * 180.0 / 3.14159:.2f} deg)')
        else:
            self.get_logger().warn('No IK solution found - pose is NOT FEASIBLE')

    def check_ik_feasibility(self, target_pose):
        """
        Check if a target pose is reachable using PyKDL.

        Args:
            target_pose: PoseStamped message with the target pose

        Returns:
            tuple: (feasible: bool, joint_positions: list or None)
        """
        try:
            # Convert ROS PoseStamped to KDL Frame
            pos = target_pose.pose.position
            ori = target_pose.pose.orientation

            # Create KDL Frame
            kdl_frame = kdl.Frame(
                kdl.Rotation.Quaternion(ori.x, ori.y, ori.z, ori.w),
                kdl.Vector(pos.x, pos.y, pos.z)
            )

            # Initial joint configuration (starting from zeros, could use current joint state)
            q_init = kdl.JntArray(self.num_joints)
            for i in range(self.num_joints):
                q_init[i] = 0.0

            # Result joint array
            q_out = kdl.JntArray(self.num_joints)

            # Solve IK
            result = self.ik_solver.CartToJnt(q_init, kdl_frame, q_out)

            # result < 0 means failure
            if result >= 0:
                # Extract joint positions
                joint_positions = [q_out[i] for i in range(self.num_joints)]

                # Verify with forward kinematics
                fk_frame = kdl.Frame()
                fk_result = self.fk_solver.JntToCart(q_out, fk_frame)

                if fk_result >= 0:
                    # Calculate position error
                    pos_error = (fk_frame.p - kdl_frame.p).Norm()

                    # Calculate orientation error
                    ori_diff = kdl_frame.M * fk_frame.M.Inverse()
                    ori_error = ori_diff.GetRotAngle()[0]  # Get rotation angle

                    self.get_logger().debug(f'Position error: {pos_error:.6f} m')
                    self.get_logger().debug(f'Orientation error: {ori_error:.6f} rad')

                    # Define thresholds
                    POSITION_THRESHOLD = 0.01  # 1 cm
                    ORIENTATION_THRESHOLD = 0.05  # ~3 degrees

                    if pos_error < POSITION_THRESHOLD and abs(ori_error) < ORIENTATION_THRESHOLD:
                        return True, joint_positions
                    else:
                        self.get_logger().debug('Solution found but does not meet accuracy thresholds')
                        return False, None
                else:
                    self.get_logger().warn('FK verification failed')
                    return False, None
            else:
                self.get_logger().debug(f'IK solver failed with result code: {result}')
                return False, None

        except Exception as e:
            self.get_logger().error(f'Error solving IK: {str(e)}')
            return False, None


def main(args=None):
    rclpy.init(args=args)

    try:
        node = IKFeasibilityChecker()

        # Spin the node
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f'Error in IK Feasibility Checker: {str(e)}', file=sys.stderr)
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
