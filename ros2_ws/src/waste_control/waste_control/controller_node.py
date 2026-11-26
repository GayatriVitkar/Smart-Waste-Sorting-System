import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, Bool
from waste_perception import sim


class ControllerNode(Node):
    def __init__(self):
        super().__init__('controller_node')

        self.subscription = self.create_subscription(
            Int32,
            '/waste/class',
            self.listener_callback,
            10
        )

        self.busy_pub = self.create_publisher(Bool, '/waste/busy', 10)

        self.last_class = None
        self.last_send_time = 0.0
        self.cooldown_sec = 4.0
        self.robot_cycle_sec = 4.0
        self.busy_until = 0.0

        self.timer = self.create_timer(0.2, self.busy_timer_callback)

        # conexión persistente SOLO para control, en otro puerto
        sim.simxFinish(-1)
        self.clientID = sim.simxStart('172.31.32.1', 19998, True, True, 5000, 5)

        if self.clientID == -1:
            self.get_logger().error('Could not connect to CoppeliaSim control port 19998')
            raise RuntimeError('Controller connection failed')

        self.get_logger().info('Controller node ready on port 19998')

    def publish_busy(self, value: bool):
        msg = Bool()
        msg.data = value
        self.busy_pub.publish(msg)

    def busy_timer_callback(self):
        now = time.time()
        if self.busy_until != 0.0 and now >= self.busy_until:
            self.publish_busy(False)
            self.busy_until = 0.0
            self.get_logger().info('Robot cycle finished, busy=False')

    def send_class_signal(self, class_id: int) -> bool:
        self.get_logger().info(f'About to send class {class_id}')

        res = sim.simxSetInt32Signal(
            self.clientID,
            'pick_and_classify',
            class_id,
            sim.simx_opmode_blocking
        )

        self.get_logger().info(f'simxSetInt32Signal return code: {res}')

        sim.simxGetPingTime(self.clientID)

        if res == sim.simx_return_ok:
            self.get_logger().info(f'Sent class {class_id} to CoppeliaSim')
            return True

        self.get_logger().error(f'Failed to send class {class_id}, return code: {res}')
        return False

    def listener_callback(self, msg):
        class_id = int(msg.data)
        now = time.time()

        if self.busy_until != 0.0:
            self.get_logger().info('Robot busy, ignoring classification')
            return

        if self.last_class == class_id and (now - self.last_send_time) < self.cooldown_sec:
            self.get_logger().info('Duplicate control signal ignored')
            return

        self.get_logger().info(f'Received class in callback: {class_id}')

        self.publish_busy(True)
        self.get_logger().info('Robot busy=True (pre-send)')
        time.sleep(0.2)

        ok = self.send_class_signal(class_id)

        if ok:
            send_done_time = time.time()
            self.last_class = class_id
            self.last_send_time = send_done_time
            self.busy_until = send_done_time + self.robot_cycle_sec
            self.get_logger().info('Control signal sent successfully')
        else:
            self.publish_busy(False)
            self.busy_until = 0.0
            self.get_logger().info('Send failed, busy=False')

    def destroy_node(self):
        if hasattr(self, 'clientID') and self.clientID != -1:
            sim.simxFinish(self.clientID)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ControllerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
