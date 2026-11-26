# -*- coding: utf-8 -*-
"""
Smart Waste Sorting System
Refined Industrial SCADA / HMI Dashboard
Connected to CoppeliaSim Edu via ZeroMQ Remote API (Port 23000)
"""

import html as html_mod
import os
import sys
import time
from datetime import datetime
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

# Import authoritative controller and state
from dashboard_state import state
from dashboard_controller import controller, DESTINATION_MAP

# -----------------------------------------------------------------------------
# Streamlit Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Waste Sorting System",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# Industrial SCADA / HMI Dark Theme CSS
# -----------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    /* Global Base */
    .stApp {
        background-color: #0c0f14;
        color: #e2e8f0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #11151e;
        border-right: 1px solid #1c2331;
    }
    
    /* Top Header Bar */
    .swss-header {
        background-color: #121722;
        border: 1px solid #1e2636;
        border-radius: 8px;
        padding: 14px 20px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .swss-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #f8fafc;
        letter-spacing: -0.01em;
    }
    .swss-subtitle {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 2px;
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #141924;
        border: 1px solid #202738;
        border-radius: 6px;
        padding: 12px 16px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.25);
    }
    div[data-testid="stMetricValue"] {
        font-family: 'Consolas', monospace;
        font-size: 1.75rem;
        font-weight: 700;
        color: #00e5ff;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #8b9bb4;
    }

    /* Status Pill Badges */
    .badge-status {
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        display: inline-block;
        font-family: monospace;
    }
    .badge-online {
        background-color: rgba(16, 185, 129, 0.12);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .badge-offline {
        background-color: rgba(239, 68, 68, 0.12);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }
    .badge-warn {
        background-color: rgba(245, 158, 11, 0.12);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .badge-info {
        background-color: rgba(56, 189, 248, 0.12);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }

    /* SCADA Card Box */
    .scada-card {
        background-color: #131722;
        border: 1px solid #1e2636;
        border-radius: 6px;
        padding: 16px;
        margin-bottom: 14px;
    }
    .scada-card-header {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #38bdf8;
        letter-spacing: 0.06em;
        border-bottom: 1px solid #1e2636;
        padding-bottom: 8px;
        margin-bottom: 12px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }

    /* Category Cards */
    .category-box {
        background-color: #141924;
        border: 1px solid #202738;
        border-radius: 6px;
        padding: 14px;
        text-align: center;
    }
    .category-plastic { border-top: 3px solid #10b981; }
    .category-glass { border-top: 3px solid #06b6d4; }
    .category-metal { border-top: 3px solid #ef4444; }
    .category-carton { border-top: 3px solid #f59e0b; }

    /* Compact Buttons */
    .stButton>button {
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        transition: all 0.2s ease;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Top Industrial Header Bar
# -----------------------------------------------------------------------------
coppelia_badge = '<span class="badge-status badge-online">CONNECTED</span>' if state.coppelia_connected else '<span class="badge-status badge-offline">DISCONNECTED</span>'

if state.sim_state == "RUNNING":
    sim_badge = '<span class="badge-status badge-online">RUNNING</span>'
elif state.sim_state == "PAUSED":
    sim_badge = '<span class="badge-status badge-warn">PAUSED</span>'
else:
    sim_badge = '<span class="badge-status badge-offline">STOPPED</span>'

cam_badge = '<span class="badge-status badge-online">ACTIVE</span>' if state.camera_connected else '<span class="badge-status badge-offline">OFFLINE</span>'
clf_badge = '<span class="badge-status badge-online">READY</span>' if state.classifier_status == "READY" else '<span class="badge-status badge-offline">ERROR</span>'

if state.robot_state in ("PICKING", "SORTING"):
    robot_badge = f'<span class="badge-status badge-info">{state.robot_state}</span>'
elif state.robot_state == "IDLE":
    robot_badge = '<span class="badge-status badge-online">IDLE</span>'
else:
    robot_badge = '<span class="badge-status badge-offline">OFFLINE</span>'

st.markdown(f"""
<div class="swss-header">
    <div>
        <div class="swss-title">Smart-Waste-Sorting-System</div>
        <div class="swss-subtitle">Real-time Vision-Guided Robotic Sorting &bull; IRB360 Delta Robot &bull; CoppeliaSim Integration</div>
    </div>
    <div style="display: flex; gap: 10px; align-items: center; flex-wrap: wrap;">
        <div><span style="font-size: 0.7rem; color: #64748b;">SIMULATOR:</span> {coppelia_badge}</div>
        <div><span style="font-size: 0.7rem; color: #64748b;">STATE:</span> {sim_badge}</div>
        <div><span style="font-size: 0.7rem; color: #64748b;">CAMERA:</span> {cam_badge}</div>
        <div><span style="font-size: 0.7rem; color: #64748b;">AI CLASSIFIER:</span> {clf_badge}</div>
        <div><span style="font-size: 0.7rem; color: #64748b;">ROBOT:</span> {robot_badge}</div>
    </div>
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Compact Sidebar Navigation & Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ♻️ Smart Waste Sorting")
    st.markdown("<div style='font-size: 0.75rem; color: #64748b; margin-bottom: 12px;'>Autonomous Robotic Sorting</div>", unsafe_allow_html=True)

    # Simulator Connection Widget
    status_color = "#10b981" if state.coppelia_connected else "#ef4444"
    status_text = "Simulator Connected" if state.coppelia_connected else "Simulator Disconnected"
    st.markdown(f"""
    <div style="background: #151a24; border: 1px solid #1f2737; border-radius: 4px; padding: 8px 12px; margin-bottom: 14px; display: flex; align-items: center; gap: 8px;">
        <div style="width: 8px; height: 8px; border-radius: 50%; background: {status_color};"></div>
        <div style="font-size: 0.74rem; font-weight: 600; color: #94a3b8;">{status_text}</div>
    </div>
    """, unsafe_allow_html=True)

    # System Controls
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        if st.button("▶ Start", use_container_width=True, type="primary"):
            state.request_command("START")
        if st.button("⏸ Pause", use_container_width=True):
            state.request_command("PAUSE")
    with col_c2:
        if st.button("⏹ Stop", use_container_width=True):
            state.request_command("STOP")
        if st.button("🔄 Reset", use_container_width=True):
            state.request_command("RESET")

    st.markdown("---")
    st.markdown("<div style='font-size: 0.72rem; font-weight: 700; color: #64748b; letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 6px;'>Navigation</div>", unsafe_allow_html=True)
    nav_view = st.radio(
        "Navigation Menu",
        ["Overview", "Live Inspection", "Sorting Analytics", "Event History", "Settings"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    # Compact Auto-refresh toggle
    auto_refresh = st.checkbox("Auto-refresh", value=True)
    refresh_rate = 1.5

# Fetch Current-Run metrics (isolated from historical inflation)
current_run_metrics = state.get_run_metrics()

# -----------------------------------------------------------------------------
# SCREEN 1: OVERVIEW
# -----------------------------------------------------------------------------
if nav_view == "Overview":
    # Top KPI Metrics Row (Current Run)
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    
    kpi1.metric("Items Inspected", f"{current_run_metrics['total_inspected']:,}")
    kpi2.metric("Items Sorted Successfully", f"{current_run_metrics['total_sorted']:,}")
    kpi3.metric("Sorting Failures", f"{current_run_metrics['total_failed']:,}")

    # Verified Success Rate (N/A if no eligible outcomes)
    succ_rate = current_run_metrics['success_rate']
    rate_str = f"{succ_rate:.1f}%" if succ_rate is not None else "N/A"
    kpi4.metric("Verified Success Rate", rate_str)

    # Average Processing Time (N/A if no valid timings)
    avg_t = current_run_metrics['avg_processing_time']
    time_str = f"{avg_t:.2f}s" if avg_t is not None else "N/A"
    kpi5.metric("Avg Processing Time", time_str)

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

    # Visual Workflow Bar
    stage_name = state.current_stage
    stage_highlight = {
        "READY": ("#64748b", "System Ready"),
        "IN_TRANSIT": ("#38bdf8", "In Transit on Conveyor"),
        "DETECTED": ("#f59e0b", "Object Detected at Sensor"),
        "CLASSIFIED": ("#00e5ff", "AI Classification Complete"),
        "WAITING_PICKUP": ("#a855f7", "Waiting at Pick Station"),
        "SORTING": ("#38bdf8", "IRB360 Executing Pick & Place"),
        "VERIFIED_PLACEMENT": ("#10b981", "Verified Placement in Bin"),
        "CONFIRMED_FAILURE": ("#ef4444", "Missed Grasp &rarr; Rejected to Gray Bin"),
        "UNVERIFIED": ("#f59e0b", "Outcome Unverified")
    }
    st_color, st_label = stage_highlight.get(stage_name, ("#64748b", stage_name))

    st.markdown(f"""
    <div class="scada-card">
        <div class="scada-card-header">
            <span>Workflow Sequence</span>
            <span style="color: {st_color}; font-weight: 700; font-family: monospace;">Stage: {st_label}</span>
        </div>
        <div style="display: flex; justify-content: space-between; align-items: center; font-size: 0.74rem; font-family: monospace; flex-wrap: wrap; gap: 6px;">
            <div style="padding: 6px 12px; background: {'rgba(56, 189, 248, 0.15)' if state.conveyor_state == 'RUNNING' else '#181e2b'}; border: 1px solid #232c3d; border-radius: 4px;">
                1. Conveyor ({state.conveyor_state})
            </div>
            <div style="color: #475569;">&rarr;</div>
            <div style="padding: 6px 12px; background: {'rgba(0, 229, 255, 0.15)' if stage_name in ('DETECTED', 'CLASSIFIED') else '#181e2b'}; border: 1px solid #232c3d; border-radius: 4px;">
                2. AI Inspection ({state.latest_inspection['category'].upper() if state.latest_inspection['category'] else 'Waiting'})
            </div>
            <div style="color: #475569;">&rarr;</div>
            <div style="padding: 6px 12px; background: {'rgba(168, 85, 247, 0.15)' if state.robot_state in ('PICKING', 'SORTING') else '#181e2b'}; border: 1px solid #232c3d; border-radius: 4px;">
                3. Robot Sorting ({state.robot_state})
            </div>
            <div style="color: #475569;">&rarr;</div>
            <div style="padding: 6px 12px; background: {'rgba(16, 185, 129, 0.15)' if stage_name == 'VERIFIED_PLACEMENT' else '#181e2b'}; border: 1px solid #232c3d; border-radius: 4px;">
                4. Sorting Bins
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 4 Category Cards: Plastic, Glass, Metal, Carton
    st.markdown("<div style='font-size: 0.8rem; font-weight: 700; color: #94a3b8; margin-bottom: 8px; text-transform: uppercase; letter-spacing: 0.05em;'>Category Destinations &amp; Current Run Counts</div>", unsafe_allow_html=True)
    c_p, c_g, c_m, c_c = st.columns(4)

    categories_info = [
        ("PLASTIC", "Plastic Bin", current_run_metrics['category_counts']['plastic'], "category-plastic", "#10b981", current_run_metrics['last_sorted'].get('plastic')),
        ("GLASS", "Glass Bin", current_run_metrics['category_counts']['glass'], "category-glass", "#06b6d4", current_run_metrics['last_sorted'].get('glass')),
        ("METAL", "Metal Bin", current_run_metrics['category_counts']['metal'], "category-metal", "#ef4444", current_run_metrics['last_sorted'].get('metal')),
        ("CARTON", "Carton Bin", current_run_metrics['category_counts']['carton'], "category-carton", "#f59e0b", current_run_metrics['last_sorted'].get('carton')),
    ]

    for col, (name, dest, count, css_cls, color, last_ts) in zip([c_p, c_g, c_m, c_c], categories_info):
        with col:
            ts_str = last_ts[-8:] if last_ts else "--"
            st.markdown(f"""
            <div class="category-box {css_cls}">
                <div style="font-size: 0.88rem; font-weight: 700; color: {color};">{name}</div>
                <div style="font-size: 0.72rem; color: #64748b; margin-top: 2px;">{dest}</div>
                <div style="font-size: 2.1rem; font-weight: 700; color: #f8fafc; font-family: monospace; margin: 6px 0;">{count}</div>
                <div style="font-size: 0.68rem; color: #475569;">Last sorted: {ts_str}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Recent Sorting Activity Row
    ov_c1, ov_c2 = st.columns([1.1, 1])

    with ov_c1:
        st.markdown("""
        <div class="scada-card">
            <div class="scada-card-header"><span>Current Run Material Breakdown</span></div>
        </div>
        """, unsafe_allow_html=True)

        cats = ["Plastic", "Glass", "Metal", "Carton"]
        vals = [
            current_run_metrics['category_counts']['plastic'],
            current_run_metrics['category_counts']['glass'],
            current_run_metrics['category_counts']['metal'],
            current_run_metrics['category_counts']['carton']
        ]

        if sum(vals) > 0:
            fig_bar = go.Figure(data=[go.Bar(
                x=cats,
                y=vals,
                marker=dict(color=["#10b981", "#06b6d4", "#ef4444", "#f59e0b"]),
                text=vals,
                textposition='auto',
            )])
            fig_bar.update_layout(
                template="plotly_dark",
                paper_bgcolor="#131722",
                plot_bgcolor="#131722",
                margin=dict(l=15, r=15, t=10, b=20),
                height=220,
                yaxis=dict(gridcolor="#1e2636", title="Verified Count"),
                xaxis=dict(title="")
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.markdown("<div style='padding: 30px; text-align: center; color: #475569; font-size: 0.8rem;'>No items sorted in Current Run. Click [▶ Start] to begin sorting.</div>", unsafe_allow_html=True)

    with ov_c2:
        recent_events = state.get_recent_events(limit=5, run_filter=state.current_run_id)
        if recent_events:
            event_items = []
            for ev in recent_events:
                o_color = "#10b981" if ev['outcome'] == "SUCCESS" else ("#ef4444" if ev['outcome'] == "FAILED" else "#f59e0b")
                ts_display = html_mod.escape(str(ev['timestamp'])[-8:])
                cat_display = html_mod.escape(str(ev['category']).upper())
                dest_display = html_mod.escape(str(ev['destination']))
                out_display = html_mod.escape(str(ev['outcome']))
                item_html = (
                    f'<div style="padding: 6px 0; border-bottom: 1px solid #1c2433; font-size: 0.74rem; font-family: \'JetBrains Mono\', \'Fira Code\', monospace; display: flex; justify-content: space-between; align-items: center;">'
                    f'<div><span style="color: #64748b;">{ts_display}</span> &bull; <strong style="color: #e2e8f0;">{cat_display}</strong> &rarr; <span style="color: #94a3b8;">{dest_display}</span></div>'
                    f'<div><span style="color: {o_color}; font-weight: 700;">{out_display}</span></div>'
                    f'</div>'
                )
                event_items.append(item_html)
            feed_content = "".join(event_items)
            feed_body = f"<div style='max-height: 220px; overflow-y: auto; padding: 0 4px;'>{feed_content}</div>"
        else:
            feed_body = "<div style='padding: 30px; text-align: center; color: #475569; font-size: 0.8rem;'>No sorting activity yet.</div>"

        card_html = (
            f'<div class="scada-card">'
            f'<div class="scada-card-header"><span>Recent Sorting Activity (Audit Feed)</span></div>'
            f'{feed_body}'
            f'</div>'
        )
        st.markdown(card_html, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# SCREEN 2: LIVE INSPECTION
# -----------------------------------------------------------------------------
elif nav_view == "Live Inspection":
    st.markdown("### 📷 Live Camera Inspection")
    st.markdown("<div style='font-size: 0.78rem; color: #64748b; margin-bottom: 14px;'>Real-time frame retrieval from CoppeliaSim vision sensor (/blobDetectionCamera_camera)</div>", unsafe_allow_html=True)

    cam_col, diag_col = st.columns([1.2, 1])

    with cam_col:
        st.markdown("""
        <div class="scada-card">
            <div class="scada-card-header">
                <span>Overhead Vision Sensor Stream</span>
                <span style="font-size: 0.7rem; color: #64748b;">CoppeliaSim Native</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if state.latest_frame is not None and state.camera_connected:
            st.image(
                state.latest_frame,
                caption=f"Sensor Resolution: {state.latest_frame.shape[1]}x{state.latest_frame.shape[0]} RGB | Orientation: Upright",
                use_container_width=True
            )
        else:
            if not state.coppelia_connected:
                st.error("⚠️ CoppeliaSim Remote API disconnected. Ensure CoppeliaSim is running on port 23000.")
            elif state.sim_state != "RUNNING":
                st.warning("Simulation is stopped. Click [▶ Start] in the sidebar to activate conveyor and camera feed.")
            else:
                st.info("Vision sensor initializing... Waiting for active frame.")

    with diag_col:
        st.markdown("""
        <div class="scada-card">
            <div class="scada-card-header"><span>Latest Inspection Diagnostics</span></div>
        </div>
        """, unsafe_allow_html=True)

        insp = state.latest_inspection
        cat = insp.get("category")
        conf = insp.get("confidence", 0.0)
        low_conf = insp.get("low_confidence", False)

        if cat:
            cat_color = "#f59e0b" if cat == "carton" else ("#06b6d4" if cat == "glass" else ("#ef4444" if cat == "metal" else "#10b981"))
            dest_name = insp.get("destination", "Pending Destination")

            st.markdown(f"""
            <div style="background-color: #141924; border: 1px solid #202738; border-radius: 6px; padding: 14px; margin-bottom: 12px;">
                <div style="font-size: 0.72rem; color: #64748b; text-transform: uppercase;">Detected Waste Category</div>
                <div style="font-size: 1.85rem; font-weight: 700; color: {cat_color}; font-family: monospace;">{cat.upper()}</div>
                <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 4px;">
                    Assigned Destination: <strong>{dest_name}</strong>
                </div>
                <div style="font-size: 0.72rem; color: #64748b; margin-top: 2px;">
                    Inference Time: <strong>{insp.get('processing_time', 0)*1000:.1f} ms</strong> &bull; Timestamp: <strong>{insp.get('timestamp')}</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Confidence Indicator Bar
            st.markdown(f"<div style='font-size: 0.75rem; font-weight: 600; color: #94a3b8; margin-bottom: 4px;'>Model Confidence: {conf*100:.1f}%</div>", unsafe_allow_html=True)
            st.progress(min(max(conf, 0.0), 1.0))

            if low_conf:
                st.warning(f"⚠️ Confidence below threshold ({state.low_confidence_threshold*100:.0f}%). Flagged for operator review.")

            # Full Category Probability Breakdown
            st.markdown("<div style='font-size: 0.75rem; font-weight: 700; color: #38bdf8; margin: 12px 0 6px 0; text-transform: uppercase;'>Probability Distribution</div>", unsafe_allow_html=True)
            p_dict = insp.get("raw_probs", {})
            df_probs = pd.DataFrame({
                "Category": [c.capitalize() for c in p_dict.keys()],
                "Probability (%)": [v * 100.0 for v in p_dict.values()]
            })

            fig_p = px.bar(
                df_probs,
                x="Probability (%)",
                y="Category",
                orientation='h',
                color="Category",
                color_discrete_map={
                    "Carton": "#f59e0b",
                    "Glass": "#06b6d4",
                    "Metal": "#ef4444",
                    "Plastic": "#10b981"
                }
            )
            fig_p.update_layout(
                template="plotly_dark",
                paper_bgcolor="#131722",
                plot_bgcolor="#131722",
                height=170,
                margin=dict(l=10, r=10, t=5, b=10),
                showlegend=False,
                xaxis=dict(range=[0, 100], gridcolor="#1e2636")
            )
            st.plotly_chart(fig_p, use_container_width=True)
        else:
            st.markdown("""
            <div style="padding: 30px; text-align: center; color: #64748b; font-size: 0.8rem;">
                No object currently in inspection zone.<br>
                Objects arriving under the vision sensor will be automatically captured and classified.
            </div>
            """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# SCREEN 3: SORTING ANALYTICS
# -----------------------------------------------------------------------------
elif nav_view == "Sorting Analytics":
    st.markdown("### 📊 Performance & Sorting Analytics")

    # Filter toggle between Current Run and Lifetime
    an_scope = st.radio("Analytics Scope:", ["Current Run", "Lifetime Historical"], horizontal=True)
    
    if an_scope == "Current Run":
        an_metrics = current_run_metrics
    else:
        an_metrics = state.get_lifetime_metrics()

    r1_c1, r1_c2 = st.columns(2)

    with r1_c1:
        st.markdown(f"""
        <div class="scada-card">
            <div class="scada-card-header"><span>Recovered Material Composition ({an_scope})</span></div>
        </div>
        """, unsafe_allow_html=True)

        cats = ["Plastic", "Glass", "Metal", "Carton"]
        vals = [
            an_metrics['category_counts']['plastic'],
            an_metrics['category_counts']['glass'],
            an_metrics['category_counts']['metal'],
            an_metrics['category_counts']['carton']
        ]

        if sum(vals) > 0:
            fig_donut = go.Figure(data=[go.Pie(
                labels=cats,
                values=vals,
                hole=0.55,
                marker=dict(colors=["#10b981", "#06b6d4", "#ef4444", "#f59e0b"])
            )])
            fig_donut.update_layout(
                template="plotly_dark",
                paper_bgcolor="#131722",
                plot_bgcolor="#131722",
                margin=dict(l=20, r=20, t=10, b=20),
                height=250
            )
            st.plotly_chart(fig_donut, use_container_width=True)
        else:
            st.info(f"No sorting data recorded for {an_scope}.")

    with r1_c2:
        st.markdown(f"""
        <div class="scada-card">
            <div class="scada-card-header"><span>Operation Outcomes Breakdown ({an_scope})</span></div>
        </div>
        """, unsafe_allow_html=True)

        outcomes = ["Verified Success", "Confirmed Failure", "Unverified"]
        outcome_vals = [an_metrics['total_sorted'], an_metrics['total_failed'], an_metrics['total_unverified']]

        if sum(outcome_vals) > 0:
            fig_out = go.Figure(data=[go.Bar(
                x=outcomes,
                y=outcome_vals,
                marker=dict(color=["#10b981", "#ef4444", "#f59e0b"]),
                text=outcome_vals,
                textposition='auto'
            )])
            fig_out.update_layout(
                template="plotly_dark",
                paper_bgcolor="#131722",
                plot_bgcolor="#131722",
                margin=dict(l=20, r=20, t=10, b=20),
                height=250,
                yaxis=dict(gridcolor="#1e2636", title="Count")
            )
            st.plotly_chart(fig_out, use_container_width=True)
        else:
            st.info(f"No outcome records available for {an_scope}.")

    # Historical Cycle Duration Trend
    st.markdown("""
    <div class="scada-card">
        <div class="scada-card-header"><span>Processing Cycle Duration (Seconds)</span></div>
    </div>
    """, unsafe_allow_html=True)

    rf = state.current_run_id if an_scope == "Current Run" else None
    events = state.get_recent_events(limit=50, run_filter=rf)
    sorted_events = [e for e in events if e.get('outcome') == 'SUCCESS' and e.get('processing_time', 0) > 0]

    if sorted_events:
        df_time = pd.DataFrame(sorted_events)
        fig_time = px.line(
            df_time,
            x="timestamp",
            y="processing_time",
            markers=True,
            color="category",
            color_discrete_map={
                "plastic": "#10b981",
                "glass": "#06b6d4",
                "metal": "#ef4444",
                "carton": "#f59e0b"
            }
        )
        fig_time.update_layout(
            template="plotly_dark",
            paper_bgcolor="#131722",
            plot_bgcolor="#131722",
            margin=dict(l=20, r=20, t=10, b=20),
            height=240,
            xaxis=dict(title="Timestamp", gridcolor="#1e2636"),
            yaxis=dict(title="Duration (s)", gridcolor="#1e2636")
        )
        st.plotly_chart(fig_time, use_container_width=True)
    else:
        st.info("Cycle duration trends will populate as successful sort operations are recorded.")

# -----------------------------------------------------------------------------
# SCREEN 4: EVENT HISTORY
# -----------------------------------------------------------------------------
elif nav_view == "Event History":
    st.markdown("### 📜 Persistent Event History & Audit Log")
    st.markdown("<div style='font-size: 0.78rem; color: #64748b; margin-bottom: 14px;'>SQLite database storage (waste_sorting_events.db) preserving all operational records</div>", unsafe_allow_html=True)

    f_col1, f_col2, f_col3, f_col4 = st.columns([1, 1, 1, 1])
    with f_col1:
        outcome_filter = st.selectbox("Filter Outcome:", ["ALL", "SUCCESS", "FAILED", "UNVERIFIED"])
    with f_col2:
        run_filter_choice = st.selectbox("Run Scope:", ["All Runs", f"Current Run Only (Run #{state.current_run_id})"])
        rf = state.current_run_id if "Current Run" in run_filter_choice else None
    with f_col3:
        limit_count = st.selectbox("Record Limit:", [25, 50, 100, 250], index=1)
    with f_col4:
        st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
        clear_confirm = st.checkbox("Confirm Delete All History", value=False)
        if clear_confirm:
            if st.button("🗑️ Delete All Database Records", type="secondary"):
                state.reset_all_database_history()
                st.success("Database records deleted.")
                st.rerun()

    events_list = state.get_recent_events(limit=limit_count, outcome_filter=outcome_filter, run_filter=rf)

    if events_list:
        df_events = pd.DataFrame(events_list)
        df_display = df_events[["id", "run_id", "timestamp", "stage", "category", "confidence", "destination", "outcome", "processing_time", "details"]].copy()
        df_display["confidence"] = df_display["confidence"].apply(lambda v: f"{v*100:.1f}%")
        df_display["processing_time"] = df_display["processing_time"].apply(lambda v: f"{v:.2f}s" if v > 0 else "--")
        df_display.columns = ["ID", "Run #", "Timestamp", "Stage", "Category", "Confidence", "Destination", "Outcome", "Duration", "Details"]

        st.dataframe(df_display, use_container_width=True, hide_index=True)

        csv_data = df_events.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Audit Trail to CSV",
            data=csv_data,
            file_name=f"smart_waste_sorting_events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    else:
        st.info("No records matching selected filters.")

# -----------------------------------------------------------------------------
# SCREEN 5: SETTINGS & ADVANCED DIAGNOSTICS
# -----------------------------------------------------------------------------
elif nav_view == "Settings":
    st.markdown("### ⚙️ System Settings")

    col_s1, col_s2 = st.columns(2)

    with col_s1:
        st.markdown("""
        <div class="scada-card">
            <div class="scada-card-header"><span>Connection &amp; Environment</span></div>
        </div>
        """, unsafe_allow_html=True)
        st.write(f"**CoppeliaSim Status:** {'Connected (Active RPC)' if state.coppelia_connected else 'Disconnected'}")
        st.write(f"**Scene File:** `classifier_scene.ttt`")
        st.write(f"**Camera Sensor:** `/blobDetectionCamera_camera` ({'Active' if state.camera_connected else 'Offline'})")
        st.write(f"**AI Classifier:** {state.classifier_status}")

    with col_s2:
        st.markdown("""
        <div class="scada-card">
            <div class="scada-card-header"><span>Quality Assurance Threshold</span></div>
        </div>
        """, unsafe_allow_html=True)
        new_thresh = st.slider(
            "Low-Confidence Flag Threshold",
            min_value=0.50,
            max_value=0.95,
            value=float(state.low_confidence_threshold),
            step=0.05,
            help="Predictions with confidence below this threshold are flagged for manual operator review."
        )
        if new_thresh != state.low_confidence_threshold:
            state.low_confidence_threshold = new_thresh
            st.success(f"Threshold updated to {new_thresh*100:.0f}%.")

    # Verified Category-to-Bin Mapping Table
    st.markdown("""
    <div class="scada-card">
        <div class="scada-card-header"><span>Verified Category-to-Bin Mappings</span></div>
    </div>
    """, unsafe_allow_html=True)
    df_cat_map = pd.DataFrame([
        {"Category": "PLASTIC", "Verified Physical Destination": "Plastic Bin (Conveyor Placed)", "Target Coordinate": "[-0.811, -0.079, +0.818]", "Destination Cavity Position": "[-1.317, -0.079, +0.250]"},
        {"Category": "GLASS", "Verified Physical Destination": "Glass Bin (Conveyor Placed)", "Target Coordinate": "[+0.112, +0.197, +0.818]", "Destination Cavity Position": "[+0.635, +0.246, +0.250]"},
        {"Category": "METAL", "Verified Physical Destination": "Metal Bin (Chute Placed)", "Target Coordinate": "[+0.121, -0.103, +0.818]", "Destination Cavity Position": "[+0.629, -0.072, +0.250]"},
        {"Category": "CARTON", "Verified Physical Destination": "Carton Bin (Conveyor Placed)", "Target Coordinate": "[-0.805, +0.196, +0.818]", "Destination Cavity Position": "[-1.320, +0.196, +0.250]"},
        {"Category": "REJECT", "Verified Physical Destination": "Gray Rejection Bin (Conveyor Terminus)", "Target Coordinate": "Belt End Trigger", "Destination Cavity Position": "[-0.328, -0.130, +0.062]"}
    ])
    st.table(df_cat_map)

    # Collapsed Advanced Diagnostics Section
    with st.expander("🛠️ Advanced Diagnostics & Technical Configuration", expanded=False):
        d_c1, d_c2 = st.columns(2)
        with d_c1:
            st.markdown("**Remote API Architecture**")
            st.code(f"""Protocol : ZeroMQ Remote API
Host     : 127.0.0.1
Port     : 23000
Process  : PID {os.getpid()}
Threads  : {controller.thread.name if controller.thread else 'None'}""", language="text")

            st.markdown("**Metal Bin & Paper_box Scene Investigation**")
            st.markdown("""
            > **Technical Note on Scene Alias:**
            > In the CoppeliaSim scene hierarchy, the physical bin receiving objects from `Target_drop_metal` 
            > via `ShortConveyorBeltMetal` is named `Paper_box` in the scene tree (due to reuse of V-REP asset models).
            > However, physical and kinematic inspection confirms this functions as the **Metal Containment Bin** 
            > located at $(+0.629, -0.072, +0.250)$.
            """)

        with d_c2:
            st.markdown("**CNN Model Architecture (classifier_second.h5)**")
            st.code("""Sequential CNN:
- Conv2D(32, (3, 3), activation='relu', same) -> MaxPool(2, 2)
- Conv2D(64, (3, 3), activation='relu', same) -> MaxPool(2, 2)
- Conv2D(128, (3, 3), activation='relu', same) -> MaxPool(2, 2)
- Flatten() -> Dense(64, 'relu') -> Dropout(0.3)
- Dense(4, 'softmax')
Input Tensor : (64, 64, 3) RGB Normalized [0, 1]
Output Array : [0: Carton, 1: Glass, 2: Metal, 3: Plastic]""", language="text")

            st.markdown("**Simulation Signal Registers**")
            st.code("""Signals Monitored / Commanded:
- takeImage        : Sensor 3 trigger signal
- pickupReady      : Station arrival & belt brake trigger
- pick_and_classify: Target class integer (0..3)
- robot_busy       : IRB360 active motion semaphore
- pad_switch       : Suction pad vacuum actuator""", language="text")

# -----------------------------------------------------------------------------
# Auto-Refresh Execution
# -----------------------------------------------------------------------------
if auto_refresh:
    time.sleep(refresh_rate)
    st.rerun()
