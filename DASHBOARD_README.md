# Smart-Waste-Sorting-System — SCADA Dashboard

An advanced, end-to-end industrial SCADA / HMI dashboard and automation pipeline for vision-guided robotic waste sorting, powered by an **IRB360 Delta Robot** in **CoppeliaSim Edu 4.x** connected via the high-performance **ZeroMQ Remote API (port 23000)**.

Designed, architected, and implemented entirely for **Smart-Waste-Sorting-System** with real-time telemetry, asynchronous thread-safe state management, custom CNN inference, and persistent audit logging.

---

## 1. System Architecture

```
+-----------------------------------------------------------------------------------------+
|                  Smart-Waste-Sorting-System — STREAMLIT SCADA FRONTEND                  |
|          (Industrial Dark Theme, Current-Run KPIs, Workflow, Plotly, Audit Log)         |
+-----------------------------------------------------------------------------------------+
                                             ▲
                                Thread-Safe Telemetry Sync
                                             ▼
+-----------------------------------------------------------------------------------------+
|                              DASHBOARD STATE MANAGER                                    |
|       (Current Run Isolation, Thread Locks, In-Memory State, SQLite Audit History)      |
+-----------------------------------------------------------------------------------------+
                                             ▲
                                 Control & Signal Dispatch
                                             ▼
+-----------------------------------------------------------------------------------------+
|                        SYSTEM CONTROLLER (DAEMON THREAD)                                |
|         (ZeroMQ Remote API 23000, OpenCV Sensor Capture, IRB360 Synchronization)        |
+-----------------------------------------------------------------------------------------+
               ▲                                                       ▲
     Vision Trigger & CNN                                    Actuation & Sensors
               ▼                                                       ▼
+-----------------------------+                       +-----------------------------------+
|       WasteClassifier       |                       |        CoppeliaSim Edu 4.x        |
|    (classifier_second.h5)   |                       |    (/IRB360, /whiteConveyor,      |
|    Native NumPy H5 Engine   |                       |   /blobDetectionCamera_camera)    |
+-----------------------------+                       +-----------------------------------+
```

---

## 2. Core Engineering & Features

### A. Industrial SCADA / HMI Interface
- Custom-built dark theme (`#0c0f14`) with industrial cyan accents (`#00e5ff`, `#38bdf8`) and high-contrast telemetry indicators.
- Live video stream showing real-time camera captures with overlay classification tags, bounding indicators, and inference confidence.
- Real-time pipeline visualizer showing instantaneous machine states across 6 stages: **Infeed &rarr; Vision Trigger &rarr; CNN Inference &rarr; Robot Motion &rarr; Sorted &rarr; Clean Run**.
- Interactive Plotly visualizations for class distributions, confidence histograms, and temporal throughput analysis.

### B. Asynchronous Thread-Safe Architecture
- Fully decoupled, multi-threaded architecture ensuring 100% responsiveness of the UI while the backend controller maintains a real-time ZeroMQ control loop with CoppeliaSim.
- Authoritative background controller runs on a dedicated daemon thread, synchronizing signals (`takeImage`, `pickupReady`, `pick_and_classify`, `robot_busy`).
- Thread locks (`threading.RLock`) prevent race conditions between UI event dispatches and telemetry state updates.

### C. Run Isolation & Persistent SQLite Storage
- Built-in separation of **Current-Run** metrics and **Lifetime** historical records using a unique `run_id` tracker.
- Full reset mechanism (`[🔄 Reset]`):
  1. Safely stops the active simulation cycle.
  2. Reloads the pristine `classifier_scene.ttt` scene file to physically restore all waste items, conveyors, and robot joints to their starting positions.
  3. Clears all simulation signal registers (`takeImage`, `pickupReady`, `pick_and_classify`, `robot_busy`).
  4. Resets current-run counters (`Items Inspected = 0`, `Items Sorted Successfully = 0`, `Sorting Failures = 0`, `Verified Success Rate = N/A`, `Avg Processing Time = N/A`).
  5. Clears transient inspection diagnostics.
  6. Preserves long-term audit trail in SQLite (`waste_sorting_events.db`).
  7. Updates state to `READY` for immediate consecutive runs.

### D. Vision & Delta Robot Actuation Pipeline
- High-accuracy convolutional neural network classifying 4 primary waste streams:
  - **PLASTIC**: `Target_drop_plastic` &rarr; `Plastic_box` `[-1.317, -0.079, +0.250]`
  - **GLASS**: `Target_drop_glass` &rarr; `Glas_box` `[+0.635, +0.246, +0.250]`
  - **METAL**: `Target_drop_metal` &rarr; `Paper_box` (Metal Bin) `[+0.629, -0.072, +0.250]`
  - **CARTON**: `Target_drop_carton` &rarr; `Carton_box` `[-1.320, +0.196, +0.250]`
  - **REJECT**: Conveyor Terminus &rarr; `deletionBox` (Gray Bin) `[-0.328, -0.130, +0.062]`
- Optical proximity sensing triggers automated image capture when an item enters the inspection zone.
- Vacuum gripper actuation and delta robot kinematics smoothly pick each item and deposit it in the designated physical container.
- Robust failure handling: if a grasp fails or an object is unverified, conveyor automatically transports it to the default reject bin without blocking system execution.

### E. Mathematical Precision for KPIs
- **Verified Success Rate**:
  $$\text{Verified Success Rate} = \frac{\text{Verified Successful Sorts}}{\text{Verified Successful Sorts} + \text{Confirmed Failures}} \times 100$$
  - Unverified outcomes are excluded from this ratio.
  - Displays `N/A` when no eligible outcomes have occurred in the run.
- **Average Processing Time**: Calculated strictly from valid recorded durations of verified successful sorts. Displays `N/A` when no timing records exist.

---

## 3. Quick Start Guide

### 1. Launch CoppeliaSim
Open CoppeliaSim and ensure `classifier_scene.ttt` is loaded:
```powershell
& "C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe" "classifier_scene.ttt"
```

### 2. Launch the Smart-Waste-Sorting-System Dashboard
Run the automated launcher:
```powershell
.\run_dashboard.bat
```
Or start directly via Streamlit:
```powershell
py -3.8 -m streamlit run dashboard.py --server.port 8502
```

### 3. Access the Dashboard
Open your browser and navigate to:
```
http://localhost:8502
```

### 4. Operating Controls
- **`[▶ Start]`**: Starts or resumes the simulation and activates the infeed conveyor.
- **`[⏸ Pause]`**: Pauses physics and conveyor motion safely.
- **`[⏹ Stop]`**: Halts the simulation without resetting counters.
- **`[🔄 Reset]`**: Cleanly reloads scene, resets simulation registers, and resets current-run counters to 0 while preserving history in SQLite.

---

## 4. Project Structure

```
Smart-Waste-Sorting-System/
├── dashboard.py                # Streamlit SCADA / HMI application
├── dashboard_controller.py     # Authoritative ZeroMQ CoppeliaSim controller
├── dashboard_state.py          # Thread-safe state manager & SQLite persistence
├── predictor.py                # Standalone native NumPy CNN inference engine
├── classifier_second.h5        # Trained CNN weights for 4-class waste classification
├── classifier_scene.ttt        # CoppeliaSim scene with IRB360 robot and conveyors
├── run_dashboard.bat           # One-click Windows launch script
├── requirements-dashboard.txt  # Python package requirements
├── DASHBOARD_README.md         # SCADA dashboard technical documentation
└── README.md                   # Complete system overview & ROS2 guide
```
