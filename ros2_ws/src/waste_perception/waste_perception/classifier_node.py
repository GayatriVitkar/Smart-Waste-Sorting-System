import os
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Int32, Bool
from cv_bridge import CvBridge
import numpy as np
import cv2

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout


class ClassifierNode(Node):
    def __init__(self):
        super().__init__('classifier_node')

        self.image_sub = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        self.trigger_sub = self.create_subscription(
            Bool,
            '/waste/trigger',
            self.trigger_callback,
            10
        )

        self.busy_sub = self.create_subscription(
            Bool,
            '/waste/busy',
            self.busy_callback,
            10
        )

        self.publisher_ = self.create_publisher(Int32, '/waste/class', 10)
        self.bridge = CvBridge()

        self.img_width = 64
        self.img_height = 64
        self.class_names = ("carton", "glass", "metal", "plastic")

        self.robot_busy = False
        self.latest_image = None

        model_path = '/ros2_ws/models/classifier_second.h5'
        if not os.path.exists(model_path):
            self.get_logger().error(f'Model not found: {model_path}')
            raise RuntimeError('Model file missing')

        self.model = Sequential([
            Conv2D(32, (3, 3), activation='relu', padding='same',
                   input_shape=(self.img_width, self.img_height, 3)),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation='relu', padding='same'),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(4, activation='softmax')
        ])

        self.model.load_weights(model_path)
        self.get_logger().info(f'Weights loaded from {model_path}')

    def busy_callback(self, msg: Bool):
        self.robot_busy = msg.data
        self.get_logger().info(f'Busy state updated: {self.robot_busy}')

    def image_callback(self, msg):
        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
        except Exception as e:
            self.get_logger().error(f'Image conversion error: {e}')

    def trigger_callback(self, msg: Bool):
        if not msg.data:
            return

        if self.robot_busy:
            self.get_logger().info('Trigger ignored because robot is busy')
            return

        if self.latest_image is None:
            self.get_logger().info('Trigger received but no image available yet')
            return

        try:
            img = cv2.resize(self.latest_image, (self.img_width, self.img_height))

            x = img.astype(np.float32) / 255.0
            x = np.expand_dims(x, axis=0)

            pred = self.model.predict(x, verbose=0)
            class_id = int(np.argmax(pred, axis=-1)[0])
            confidence = float(np.max(pred))

            out_msg = Int32()
            out_msg.data = class_id
            self.publisher_.publish(out_msg)

            self.get_logger().info(
                f'Triggered prediction: {self.class_names[class_id]} '
                f'(id={class_id}, conf={confidence:.3f})'
            )

        except Exception as e:
            self.get_logger().error(f'Classification error: {e}')


def main(args=None):
    rclpy.init(args=args)
    node = ClassifierNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()