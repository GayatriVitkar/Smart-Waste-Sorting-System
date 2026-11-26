import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from cv_bridge import CvBridge
import numpy as np

from waste_perception import sim


class CameraNode(Node):
    def __init__(self):
        super().__init__('camera_node')

        self.publisher_ = self.create_publisher(Image, '/camera/image_raw', 10)
        self.trigger_pub = self.create_publisher(Bool, '/waste/trigger', 10)
        self.trigger_armed = True

        self.busy_sub = self.create_subscription(
            Bool,
            '/waste/busy',
            self.busy_callback,
            10
        )

        self.bridge = CvBridge()
        self.robot_busy = False
        self.last_take_image = 0

        sim.simxFinish(-1)
        self.clientID = sim.simxStart('172.31.32.1', 19999, True, True, 5000, 5)

        if self.clientID == -1:
            self.get_logger().error('Could not connect to CoppeliaSim remote API')
            raise RuntimeError('Connection to CoppeliaSim failed')

        self.get_logger().info('Connected to CoppeliaSim')

        res, self.cam_handle = sim.simxGetObjectHandle(
            self.clientID,
            'blobDetectionCamera_camera',
            sim.simx_opmode_blocking
        )

        if res != sim.simx_return_ok:
            self.get_logger().error('Could not get camera handle')
            raise RuntimeError('Camera handle not found')

        self.get_logger().info('Camera handle acquired')

        self.timer = self.create_timer(0.1, self.timer_callback)

    def busy_callback(self, msg: Bool):
        self.robot_busy = msg.data

    def timer_callback(self):
        sig = sim.simxGetInt32Signal(
            self.clientID,
            'takeImage',
            sim.simx_opmode_blocking
        )

        if sig is not None:
            err, value = sig
            take_image = int(value) if err == sim.simx_return_ok else 0
        else:
            take_image = 0

        if take_image == 0:
            self.trigger_armed = True

        if not self.robot_busy:
            result = sim.simxGetVisionSensorImage(
                self.clientID,
                self.cam_handle,
                0,
                sim.simx_opmode_blocking
            )

            if result is not None:
                err, resolution, image = result

                if err == sim.simx_return_ok:
                    img = np.array(image, dtype=np.int16)
                    img[img < 0] += 256
                    img = img.astype(np.uint8)
                    img = img.reshape((resolution[1], resolution[0], 3))
                    img = np.flipud(img)

                    msg = self.bridge.cv2_to_imgmsg(img, encoding='rgb8')
                    self.publisher_.publish(msg)

        if take_image == 1 and self.trigger_armed and not self.robot_busy:
            trig = Bool()
            trig.data = True
            self.trigger_pub.publish(trig)
            self.get_logger().info('Published trigger for classification')
            self.trigger_armed = False

    def destroy_node(self):
        if hasattr(self, 'clientID') and self.clientID != -1:
            sim.simxFinish(self.clientID)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()