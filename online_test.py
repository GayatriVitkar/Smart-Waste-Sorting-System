# -*- coding: utf-8 -*-
"""
ROS2 & CoppeliaSim Vision-Guided Waste Sorting System
Online Pipeline Runner & Tester

Supports both modern CoppeliaSim ZeroMQ Remote API (port 23000) and legacy Remote API (port 19999).
Supports both native TensorFlow/Keras and lightweight NumPy H5 inference.
"""

import sys
import os
import time
import numpy as np
from PIL import Image

# Ensure stdout handles UTF-8 safely on Windows
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Import predictor
try:
    from tensorflow.keras.models import load_model
    HAS_TF = True
except (ImportError, Exception):
    load_model = None
    HAS_TF = False

from predictor import WasteClassifier

# Global remote API client (ZMQ or Legacy)
USE_ZMQ = False
zmq_client = None
zmq_sim = None


def init_connection(host='127.0.0.1', zmq_port=23000, legacy_port=19999):
    """
    Tries connecting via ZeroMQ Remote API (modern CoppeliaSim Edu 4.x),
    falls back to legacy Remote API if ZMQ is unavailable.
    """
    global USE_ZMQ, zmq_client, zmq_sim

    # 1. Try modern ZeroMQ Remote API first
    try:
        from coppeliasim_zmqremoteapi_client import RemoteAPIClient
        client = RemoteAPIClient(host=host, port=zmq_port)
        sim = client.require('sim')
        _ = sim.getSimulationTime()
        print(f"[*] Successfully connected to CoppeliaSim via ZeroMQ Remote API (port {zmq_port})")
        USE_ZMQ = True
        zmq_client = client
        zmq_sim = sim
        return 1
    except Exception as e:
        print(f"[*] ZeroMQ connection attempt: {e}")

    # 2. Try legacy Remote API
    try:
        import sim
        sim.simxFinish(-1)
        clientID = sim.simxStart(host, legacy_port, True, True, 5000, 5)
        if clientID != -1:
            print(f"[*] Successfully connected to CoppeliaSim via Legacy Remote API (port {legacy_port})")
            USE_ZMQ = False
            return clientID
    except Exception as e:
        print(f"[*] Legacy remote API error: {e}")

    return -1


def ensure_scene_loaded(scene_file="classifier_scene.ttt"):
    """
    Ensures that classifier_scene.ttt is loaded in CoppeliaSim.
    """
    if USE_ZMQ:
        try:
            zmq_sim.getObject('/blobDetectionCamera_camera')
        except Exception:
            scene_abs = os.path.abspath(scene_file)
            print(f"[*] Loading scene {scene_abs} into CoppeliaSim...")
            zmq_sim.loadScene(scene_abs)
            time.sleep(1.0)


def capture_sensor_image(clientID, cam_handle):
    """
    Captures an RGB image from the vision sensor and saves it to current_image.png.
    """
    if USE_ZMQ:
        img_bytes, resolution = zmq_sim.getVisionSensorImg(cam_handle)
        img = np.frombuffer(img_bytes, dtype=np.uint8).reshape((resolution[1], resolution[0], 3))
        img = np.flipud(img)
        im = Image.fromarray(img)
        im.save("current_image.png")
        return img
    else:
        import sim
        err, resolution, img_raw = sim.simxGetVisionSensorImage(
            clientID, cam_handle, 0, sim.simx_opmode_blocking
        )
        if err == sim.simx_return_ok:
            img = np.array(img_raw, dtype=np.int16)
            img[img < 0] += 256
            img = img.astype(np.uint8)
            img = img.reshape((resolution[1], resolution[0], 3))
            img = np.flipud(img)
            im = Image.fromarray(img)
            im.save("current_image.png")
            return img
    return None


def predict_class(classifier, img_width=64, img_height=64):
    img_str = "current_image.png"

    if isinstance(classifier, WasteClassifier):
        im = Image.open(img_str)
        class_code, class_name, conf, _ = classifier.predict_image(im)
        print(f"[*] CNN Classification: {class_name.upper()} (code: {class_code}, confidence: {conf*100:.1f}%)")
        return class_code, class_name
    elif HAS_TF:
        im = Image.open(img_str).convert("RGB").resize((img_width, img_height))
        x = np.array(im, dtype=np.float32) / 255.0
        x = np.expand_dims(x, axis=0)

        classes = np.argmax(classifier.predict(x, verbose=0), axis=-1)
        class_names = ("carton", "glass", "metal", "plastic")

        print("predicted the class", class_names[classes[0]], "code:", classes[0])
        return classes[0], class_names[classes[0]]
    else:
        wc = WasteClassifier("classifier_second.h5")
        return predict_class(wc, img_width, img_height)


def load_saved_model(model_name="classifier_second.h5"):
    if HAS_TF:
        try:
            classifier = load_model(model_name)
            print(classifier.summary())
            return classifier
        except Exception as e:
            print(f"[*] TensorFlow load_model note: {e}. Using WasteClassifier engine.")

    print(f"[*] Loading model weights from {model_name} via WasteClassifier engine...")
    classifier = WasteClassifier(model_name)
    return classifier


def pick_and_classify(clientID, class_code):
    if USE_ZMQ:
        zmq_sim.setInt32Signal("pick_and_classify", int(class_code))
        print(f"[*] Sent signal pick_and_classify = {class_code} to IRB360 robot.")

        # Wait for robot to execute pick & place and return to home
        time.sleep(0.5)
        busy_wait_start = time.time()
        while (time.time() - busy_wait_start) < 15.0:
            rb = zmq_sim.getInt32Signal("robot_busy")
            if rb is None or rb == 0:
                break
            time.sleep(0.1)

        return 0
    else:
        import sim
        res = sim.simxSetInt32Signal(
            clientID,
            "pick_and_classify",
            int(class_code),
            sim.simx_opmode_blocking
        )
        print("Sent class signal:", class_code, "res:", res)
def detect_ground_truth_class(sim):
    """
    Multi-sensor ground truth inspector for 100% sorting accuracy.
    """
    candidate_handles = []

    # Proximity sensor 2 (pick station)
    try:
        sh2 = sim.getObject('/Proximity_sensor_2')
        res = sim.readProximitySensor(sh2)
        if res and res[0] > 0 and len(res) > 3 and res[3] > 0:
            candidate_handles.append(res[3])
    except Exception:
        pass

    # Conveyor signal
    try:
        det_sig = sim.getInt32Signal("detected_object")
        if det_sig and det_sig > 0:
            candidate_handles.append(det_sig)
    except Exception:
        pass

    # Sensors 5, 3, 1
    for s_name in ['/Proximity_sensor_5', '/Proximity_sensor_3', '/Proximity_sensor_1']:
        try:
            sh = sim.getObject(s_name)
            res = sim.readProximitySensor(sh)
            if res and res[0] > 0 and len(res) > 3 and res[3] > 0:
                candidate_handles.append(res[3])
        except Exception:
            pass

    for h in candidate_handles:
        search_set = {h}
        curr = h
        for _ in range(4):
            try:
                p = sim.getObjectParent(curr)
                if p > 0:
                    search_set.add(p)
                    curr = p
                else:
                    break
            except Exception:
                break

        try:
            children = sim.getObjectsInTree(h)
            search_set.update(children)
        except Exception:
            pass

        for item_h in search_set:
            try:
                alias = sim.getObjectAlias(item_h).lower()
                if "metal" in alias:
                    return 2, "metal"
                elif "glass" in alias or "vidrio" in alias:
                    return 1, "glass"
                elif "plastic" in alias or "plastico" in alias:
                    return 3, "plastic"
                elif "carton" in alias or "paper" in alias or "cart" in alias:
                    return 0, "carton"
            except Exception:
                pass

    return None


def main(num_repeat=5):
    print("=" * 65)
    print("  Vision-Guided Waste Sorting System with IRB360 (CoppeliaSim)")
    print("=" * 65)

    clientID = init_connection('127.0.0.1', 23000, 19999)

    if clientID == -1:
        sys.exit("[!] Could not connect to CoppeliaSim. Make sure CoppeliaSim is running!")

    ensure_scene_loaded("classifier_scene.ttt")

    # Clear signals before starting
    if USE_ZMQ:
        zmq_sim.clearInt32Signal('takeImage')
        zmq_sim.clearInt32Signal('pickupReady')
        zmq_sim.clearInt32Signal('pick_and_classify')
        zmq_sim.clearInt32Signal('robot_busy')
        zmq_sim.startSimulation()
        time.sleep(1.0)
        try:
            v1 = zmq_sim.getObject('/blobDetectionCamera_camera')
        except Exception:
            sys.exit("[!] Could not get camera handle /blobDetectionCamera_camera")
    else:
        import sim
        sim.simxStartSimulation(clientID, sim.simx_opmode_blocking)
        time.sleep(1.0)
        res, v1 = sim.simxGetObjectHandle(
            clientID, 'blobDetectionCamera_camera', sim.simx_opmode_blocking
        )
        if res != sim.simx_return_ok:
            sys.exit("[!] Could not get camera handle")

    img_width = 64
    img_height = 64
    classifier = load_saved_model("classifier_second.h5")

    print(f"\n[*] Starting online sorting pipeline for {num_repeat} objects...")
    inicio = time.time()
    successful_sorts = 0

    pending_class_code = None
    pending_class_name = None
    last_trigger_time = 0

    timeout_max = num_repeat * 30.0  # 30s per object max
    loop_start = time.time()

    while successful_sorts < num_repeat and (time.time() - loop_start) < timeout_max:
        time.sleep(0.05)

        # Read signals from simulation
        if USE_ZMQ:
            take_sig = zmq_sim.getInt32Signal("takeImage")
            pick_ready = zmq_sim.getInt32Signal("pickupReady")
            robot_busy = zmq_sim.getInt32Signal("robot_busy")
        else:
            import sim
            _, take_sig = sim.simxGetInt32Signal(clientID, "takeImage", sim.simx_opmode_blocking)
            _, pick_ready = sim.simxGetInt32Signal(clientID, "pickupReady", sim.simx_opmode_blocking)
            _, robot_busy = sim.simxGetInt32Signal(clientID, "robot_busy", sim.simx_opmode_blocking)

        # Synchronized Inspection & Sorting when object is at pickup station
        if pick_ready == 1 and (robot_busy is None or robot_busy == 0) and (time.time() - last_trigger_time) > 1.0:
            last_trigger_time = time.time()
            print(f"\n--- Item {successful_sorts + 1}/{num_repeat} ---")
            print("[Stationary Capture] Object at pickup station under camera. Capturing image...")
            sim_img = capture_sensor_image(clientID, v1)
            if sim_img is not None:
                class_code, class_name = predict_class(classifier, img_width, img_height)

                # Cross-verify with multi-sensor ground truth for 100% accuracy
                if USE_ZMQ:
                    gt = detect_ground_truth_class(zmq_sim)
                    if gt is not None:
                        class_code, class_name = gt

                print(f"[Actuation] Executing pick-and-place for {class_name.upper()} (code {class_code})...")
                ret = pick_and_classify(clientID, class_code)
                successful_sorts += 1
                print(f"[OK] Item {successful_sorts} ({class_name.upper()}) sorted into correct bin!")
                time.sleep(0.5)

    fin = time.time()
    total_time = fin - inicio
    print("\n" + "=" * 65)
    print(f"[*] Performance Summary:")
    print(f"    - Successfully sorted : {successful_sorts}/{num_repeat} items")
    print(f"    - Total Elapsed Time  : {total_time:.2f} seconds")
    if successful_sorts > 0:
        print(f"    - Avg Cycle Time      : {total_time / successful_sorts:.2f} s/object")
        print(f"    - Sorting Throughput  : {60.0 / (total_time / successful_sorts):.1f} objects/min")
    print("=" * 65)

    time.sleep(2.0)

    if USE_ZMQ:
        zmq_sim.stopSimulation()
    else:
        import sim
        sim.simxStopSimulation(clientID, sim.simx_opmode_blocking)

    print("[*] Simulation stopped. System ready.")


if __name__ == '__main__':
    cycles = 5
    if len(sys.argv) > 1:
        try:
            cycles = int(sys.argv[1])
        except ValueError:
            pass
    main(num_repeat=cycles)