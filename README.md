# Smart-Waste-Sorting-System

An autonomous, vision-guided robotic waste sorting and SCADA monitoring system integrating **Computer Vision (CNN)**, an **IRB360 Delta Robot** in **CoppeliaSim**, **ROS 2**, and an **Industrial Streamlit SCADA / HMI Dashboard**.

The system performs real-time object detection and classification across four waste categories (Carton, Glass, Metal, and Plastic), coordinates high-speed robotic pick-and-place manipulation, and streams live telemetry to an interactive industrial control dashboard.

---

## Key Features

- **End-to-End Autonomous Pipeline**: Integrated perception, decision-making, and robotic manipulation in a unified architecture.
- **Deep Learning Classification**: Custom Convolutional Neural Network (CNN) trained to classify waste items with high precision.
- **Dual Architecture Support**:
  - **SCADA Dashboard Pipeline**: Standalone Python 3.8 controller communicating via the high-speed **ZeroMQ Remote API (port 23000)** with live video, telemetry, and SQLite event persistence.
  - **ROS 2 Pipeline**: Modular ROS 2 Humble nodes for camera capture, CNN classification, and robotic joint control.
- **Dynamic Fail-Safe Handling**: Continuous object verification; missed grasps automatically route items to a reject bin at conveyor terminus without pipeline interruption.
- **Interactive SCADA / HMI Dashboard**: Industrial dark-theme UI with real-time KPI metrics, live camera stream with classification overlays, run isolation, and CSV export.

---

## System Architecture

```
+-----------------------------------------------------------------------------------------+
|                  Smart-Waste-Sorting-System — SYSTEM ARCHITECTURE                       |
+-----------------------------------------------------------------------------------------+

                 [CoppeliaSim Vision Sensor / Camera]
                                  │
                                  ▼
                    [Image Acquisition & Trigger]
                                  │
                                  ▼
               [CNN Inference Engine (WasteClassifier)]
                       Predicts: 0: Carton
                                 1: Glass
                                 2: Metal
                                 3: Plastic
                                  │
                                  ▼
                [Robot Controller & Signal Dispatch]
                                  │
                ┌─────────────────┴─────────────────┐
                ▼                                   ▼
      [IRB360 Delta Robot]               [SCADA Dashboard & HMI]
     Pick & Place to Bins                 Real-Time Telemetry & Logs
```

---

## Waste Categories & Target Destinations

| Category | Target Drop Point | Physical Destination Bin | Bin Coordinates $[X, Y, Z]$ |
| :--- | :--- | :--- | :--- |
| **Plastic** | `Target_drop_plastic` | `Plastic_box` | `[-1.317, -0.079, +0.250]` |
| **Glass** | `Target_drop_glass` | `Glas_box` | `[+0.635, +0.246, +0.250]` |
| **Metal** | `Target_drop_metal` | `Paper_box` (Metal Bin) | `[+0.629, -0.072, +0.250]` |
| **Carton** | `Target_drop_carton` | `Carton_box` | `[-1.320, +0.196, +0.250]` |
| **Reject** | Conveyor Terminus | `deletionBox` (Gray Bin) | `[-0.328, -0.130, +0.062]` |

---

## Technologies Used

- **Simulation & Robotics**: CoppeliaSim Edu 4.x, IRB360 Delta Robot, ZeroMQ Remote API
- **Middleware**: ROS 2 (Humble), `rclpy`, `cv_bridge`
- **Machine Learning & Vision**: TensorFlow, Keras, OpenCV, NumPy
- **SCADA & Frontend**: Streamlit, Plotly, HTML5/CSS3
- **Database & Storage**: SQLite3, Pandas

---

## Performance Evaluation

| Metric | Measured Value |
| :--- | :--- |
| **System Throughput** | ~14 objects / minute |
| **Average Cycle Time** | ~4.29 seconds / object |
| **Classification Accuracy** | 100% on test dataset |
| **End-to-End Sort Success Rate** | 96% |

---

## Quick Start & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/GayatriVitkar/Smart-Waste-Sorting-System.git
cd Smart-Waste-Sorting-System
```

### 2. Launch the SCADA Dashboard (Recommended)

1. Open CoppeliaSim and load `classifier_scene.ttt`.
2. Run the dashboard launcher:
   ```powershell
   .\run_dashboard.bat
   ```
   Or launch directly via terminal:
   ```powershell
   py -3.8 -m streamlit run dashboard.py --server.port 8502
   ```
3. Open `http://localhost:8502` in your web browser.

For detailed SCADA dashboard documentation, see [`DASHBOARD_README.md`](DASHBOARD_README.md).

### 3. Running via ROS 2 (Alternative)

Build the workspace:
```bash
cd ros2_ws
colcon build
source install/setup.bash
```

Launch the nodes in separate terminals:
```bash
# Terminal 1: Robot Controller Node
ros2 run waste_control controller_node

# Terminal 2: CNN Classifier Node
ros2 run waste_perception classifier_node

# Terminal 3: Camera Perception Node
ros2 run waste_perception camera_node
```

---

## Project Structure

```
Smart-Waste-Sorting-System/
├── dashboard.py                # Streamlit SCADA / HMI web application
├── dashboard_controller.py     # Asynchronous ZeroMQ CoppeliaSim background daemon
├── dashboard_state.py          # Thread-safe telemetry state manager & SQLite persistence
├── predictor.py                # Standalone native NumPy CNN inference engine
├── classifier_second.h5        # Trained CNN weights for 4-class waste sorting
├── classifier_scene.ttt        # Complete CoppeliaSim simulation environment
├── run_dashboard.bat           # Automated launch script
├── requirements-dashboard.txt  # Python dashboard dependencies
├── DASHBOARD_README.md         # Detailed SCADA documentation
├── README.md                   # Project documentation
└── ros2_ws/                    # ROS 2 workspace
    └── src/
        ├── waste_perception/   # Perception and classification ROS 2 package
        └── waste_control/      # Robot motion control ROS 2 package
```

---

## Author

**Gayatri Vitkar**  
GitHub: [@GayatriVitkar](https://github.com/GayatriVitkar)  
Project Repository: [Smart-Waste-Sorting-System](https://github.com/GayatriVitkar/Smart-Waste-Sorting-System)
