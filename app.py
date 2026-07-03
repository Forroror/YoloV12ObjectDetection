# =============================================================================
# Real-Time Edge Video Analytics & Object Detection Dashboard
# Stack: Python · OpenCV · Ultralytics YOLO12 · Streamlit · Plotly
# =============================================================================
# pip install streamlit opencv-python-headless ultralytics plotly pillow numpy pandas
# Run: streamlit run app.py
# =============================================================================

import difflib
import time
import tempfile
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ultralytics import YOLO

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG — must be the FIRST Streamlit call in the script
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Edge Vision Analytics · YOLO12 & Custom",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS — dark neon aesthetic
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    :root {
        --bg:      #0d0f14;
        --panel:   #131720;
        --border:  #1e2535;
        --accent:  #00f5d4;
        --text:    #f8fafc;
        --muted:   #64748b;
    }

    .stApp { background-color: var(--bg); color: var(--text); font-family: 'Inter', sans-serif; }
    h1, h2, h3 { font-family: 'Inter', sans-serif; font-weight: 700; letter-spacing: -0.025em; }
    div[data-testid="stSidebar"] { background-color: var(--panel); border-right: 1px solid var(--border); }
    div[data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace; font-weight: 600; color: var(--accent) !important; }
    .stButton>button { background: #1e2535; border: 1px solid var(--border); color: var(--text); border-radius: 8px; font-weight: 600; transition: all 0.2s ease; width: 100%; }
    .stButton>button:hover { border-color: var(--accent); color: var(--accent); box-shadow: 0 0 12px rgba(0, 245, 212, 0.15); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES / HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _dim_color(bgr_color: tuple[int, int, int], factor: float = 0.25) -> tuple[int, int, int]:
    """Dims a BGR color for non-searched items to push them into the background."""
    return tuple(max(0, int(c * factor)) for c in bgr_color)


def fuzzy_search(query: str, choices: list[str], threshold: float = 0.4) -> list[str]:
    """Matches search queries against available object labels using sequence matching."""
    if not query.strip():
        return []
    query_clean = query.strip().lower()
    matches = []
    for choice in choices:
        score = difflib.SequenceMatcher(None, query_clean, choice.lower()).ratio()
        if score >= threshold or query_clean in choice.lower():
            matches.append(choice)
    return list(set(matches))


# ─────────────────────────────────────────────────────────────────────────────
# MODEL ENGINE LOADER (Dynamic Cache Loading)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="⚙️ Loading YOLO12 Weights Engine...")
def load_model(model_path: str) -> YOLO:
    """Dynamically loads and caches the selected YOLO architecture weights."""
    return YOLO(model_path)


# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATION PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def build_bar_chart(counts: Counter, highlight_classes: list[str] = None) -> go.Figure:
    """Renders highly optimized live distribution charts."""
    if not counts:
        fig = go.Figure()
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis={"visible": False},
            yaxis={"visible": False},
            annotations=[{"text": "No live metrics stream detected", "showarrow": False, "font": {"color": "#64748b", "size": 14}}],
        )
        return fig

    labels, values = zip(*counts.most_common())
    hl = highlight_classes or []

    colors = []
    for label in labels:
        if hl:
            colors.append("#00f5d4" if label in hl else "#1e2535")
        else:
            colors.append("#3b82f6")

    fig = go.Figure(data=[go.Bar(x=labels, y=values, marker_color=colors, text=values, textposition="auto", hoverinfo="x+y")])
    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        height=240,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, tickfont=dict(color="#94a3b8")),
        yaxis=dict(showgrid=True, gridcolor="#1e2535", tickfont=dict(color="#94a3b8")),
    )
    return fig


def annotate_frame(
    frame: np.ndarray,
    results,
    conf_thresh: float,
    highlight_classes: list[str],
    all_classes: list[str],
) -> tuple[np.ndarray, Counter]:
    """Processes neural network predictions, managing color dimming and search tracking."""
    frame_counts = Counter()
    if not results or len(results) == 0:
        return frame, frame_counts

    boxes = results[0].boxes
    has_search = len(highlight_classes) > 0

    # Class-independent seed generation for consistent labeling colors
    np.random.seed(42)
    colors = {cls: tuple(int(c) for c in np.random.randint(90, 255, size=3)) for cls in all_classes}

    for box in boxes:
        conf = float(box.conf[0])
        if conf < conf_thresh:
            continue

        cls_idx = int(box.cls[0])
        cls_name = all_classes[cls_idx]
        frame_counts[cls_name] += 1

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        base_color = colors.get(cls_name, (0, 245, 212))

        # Dynamic Focus Engine: highlight matching targets, dim the rest
        if has_search:
            if cls_name in highlight_classes:
                color = base_color
                thickness = 3
                show_text = True
            else:
                color = _dim_color(base_color, factor=0.15)
                thickness = 1
                show_text = False
        else:
            color = base_color
            thickness = 2
            show_text = True

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        if show_text:
            label = f"{cls_name} {conf:.2f}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - h - 5), (x1 + w, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (13, 15, 20), 1, cv2.LINE_AA)

    return frame, frame_counts


# ─────────────────────────────────────────────────────────────────────────────
# APPLICATION INITIALIZATION
# ─────────────────────────────────────────────────────────────────────────────
if "running" not in st.session_state:
    st.session_state["running"] = False
if "history" not in st.session_state:
    st.session_state["history"] = deque(maxlen=20)

st.title("🎯 Edge Vision Analytics Dashboard")
st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR CONFIGURATION INTERFACE
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🛠️ Pipeline Controls")

    # Dynamic Weights Selector Block
    model_mode = st.radio(
        "Select Model Target Architecture:",
        ["Standard Pre-trained (YOLOv12n)", "Custom Architecture File (.pt)"],
        help="Switch between standard 80-class COCO detection or your own custom dataset weights.",
    )

    if model_mode == "Standard Pre-trained (YOLOv12n)":
        selected_model_path = "yolo12n.pt"
        st.caption("Using standard COCO weights (80 Object Classes)")
    else:
        custom_path_input = st.text_input(
            "Local Model Weights Target Path:",
            value="runs/detect/train/weights/best.pt",
            help="Specify the path to your custom-trained best.pt weight file.",
        )
        selected_model_path = custom_path_input.strip()

    # Load and map runtime classes immediately based on the selected weights path
    try:
        model = load_model(selected_model_path)
        ALL_CLASSES = list(model.names.values())
        st.success(f"Successfully bound weights. Detected classes: {len(ALL_CLASSES)}")
    except Exception as e:
        st.error(f"Failed to resolve weights path: {e}")
        st.info("Falling back to yolo12n.pt defaults to prevent runtime crash.")
        selected_model_path = "yolo12n.pt"
        model = load_model(selected_model_path)
        ALL_CLASSES = list(model.names.values())

    st.markdown("---")
    source_type = st.selectbox("Inference Ingestion Source", ["Webcam Input Channel", "Video File Upload Pipeline"])

    video_path = None
    if source_type == "Video File Upload Pipeline":
        uploaded_file = st.file_uploader("Drop video file sequence here", type=["mp4", "avi", "mov", "mkv"])
        if uploaded_file:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_file.read())
            video_path = tfile.name

    st.markdown("---")
    st.subheader("📊 Optimization Metrics")
    conf_thresh = st.slider("Confidence Cutoff Threshold", 0.10, 1.00, 0.25, step=0.05)
    frame_skip = st.slider("Asynchronous Frame Drop Skip", 1, 5, 1, step=1)

    st.markdown("---")
    col_btn_start, col_btn_stop = st.columns(2)
    with col_btn_start:
        if st.button("▶ Start"):
            st.session_state["running"] = True
    with col_btn_stop:
        if st.button("⏹ Stop"):
            st.session_state["running"] = False

# ─────────────────────────────────────────────────────────────────────────────
# REAL-TIME SEARCH MECHANISM
# ─────────────────────────────────────────────────────────────────────────────
search_query = st.text_input(
    "🔍 Context Isolation Search Engine",
    placeholder="Type labels to spotlight (e.g., person, car, or custom classes)...",
)

hl = fuzzy_search(search_query, ALL_CLASSES)
if search_query.strip():
    if hl:
        st.markdown(
            f"<div style='background:rgba(0,245,212,0.1); border:1px solid #00f5d4; padding:8px 12px; "
            f"border-radius:6px; font-size:.85rem; color:#00f5d4;'>⚡ Active Spotlight Focus Filters: <b>{', '.join(hl)}</b></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div style='background:rgba(239,68,68,0.1); border:1px solid #ef4444; padding:8px 12px; "
            "border-radius:6px; font-size:.85rem; color:#ef4444;'>⚠️ No class signature found matching your search. Displaying all objects dimly.</div>",
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# WEB LAYOUT ARCHEOLOGY
# ─────────────────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([7, 5])

with col_left:
    st.subheader("🎥 Live Edge Video Stream")
    frame_placeholder = st.empty()

with col_right:
    st.subheader("📈 Live Inference Distribution")
    chart_placeholder = st.empty()

    st.markdown("### 📋 Active Detection Stream Log")
    table_placeholder = st.empty()

st.markdown("---")
st.subheader("⚡ Core Performance Telemetry")
kpi_1, kpi_2, kpi_3, kpi_4 = st.columns(4)

kpi_frames = kpi_1.empty()
kpi_detect = kpi_2.empty()
kpi_fps = kpi_3.empty()
kpi_classes = kpi_4.empty()

# ─────────────────────────────────────────────────────────────────────────────
# DATA MANAGEMENT RENDER HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _refresh_kpis(fps_val: float):
    kpi_frames.metric("Frames Processed", f"{frame_idx:,}")
    kpi_detect.metric("Total Detections", f"{sum(last_counts.values())}")
    kpi_fps.metric("Avg FPS", f"{fps_val:.1f}")
    kpi_classes.metric("Active Classes", f"{len(last_counts)}")


def _render_table(counts: Counter, highlight_classes: list[str]):
    if counts:
        total = sum(counts.values())
        data = []
        for c, cnt in counts.most_common():
            share = (cnt / total) * 100
            prefix = "⭐ " if c in highlight_classes else ""
            data.append({"Class": f"{prefix}{c}", "Count": cnt, "Share": f"{share:.1f}%"})

        df = pd.DataFrame(data)
        table_placeholder.dataframe(
            df,
            hide_index=True,
            width="stretch",
            column_config={
                "Class": st.column_config.TextColumn("🏷️ Class Name"),
                "Count": st.column_config.NumberColumn("🔢 Unit Count", format="%d"),
                "Share": st.column_config.TextColumn("📊 Density Share"),
            },
        )
    else:
        table_placeholder.info("No objects detected above threshold.")


# ─────────────────────────────────────────────────────────────────────────────
# RUNTIME INFERENCE PROCESSING EXECUTION LOOP
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state["running"]:
    if source_type == "Webcam Input Channel":
        cap = cv2.VideoCapture(0)
    else:
        if not video_path:
            st.warning("Ingestion pipeline suspended: Upload video or toggle source back to local hardware device channel.")
            st.session_state["running"] = False
            st.rerun()
        cap = cv2.VideoCapture(video_path)

    frame_idx = 0
    start_time = time.time()
    last_counts = Counter()

    try:
        while cap.isOpened() and st.session_state["running"]:
            ret, frame = cap.read()
            if not ret:
                if source_type == "Video File Upload Pipeline":
                    st.info("Video sequence tracking execution complete.")
                else:
                    st.error("Hardware streaming context disconnected.")
                st.session_state["running"] = False
                break

            frame_idx += 1

            # Conditional inference block managing frame skipping
            if frame_idx % frame_skip == 0:
                results = model(frame, verbose=False)
                frame, last_counts = annotate_frame(frame, results, conf_thresh, hl, ALL_CLASSES)
            else:
                # Re-run rendering over skipped allocations using previous detections to optimize stream stability
                results_dummy = model(frame, verbose=False) if frame_idx == 1 else None
                if frame_idx > 1 and 'results' in locals():
                    frame, _ = annotate_frame(frame, results, conf_thresh, hl, ALL_CLASSES)

            # UI Frame Injection Buffer
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", width="stretch")

            # Execution Telemetry Computation
            elapsed = time.time() - start_time
            fps = frame_idx / elapsed if elapsed > 0 else 0.0

            if frame_idx % frame_skip == 0:
                chart_placeholder.plotly_chart(
                    build_bar_chart(last_counts, highlight_classes=hl),
                    key=f"live_metrics_chart_{frame_idx}", 
                    width="stretch",           
                    config={"displayModeBar": False},
                )
                _refresh_kpis(fps)
                _render_table(last_counts, hl)

    finally:
        cap.release()


# ─────────────────────────────────────────────────────────────────────────────
# IDLE / INITIAL STATE RENDER
# ─────────────────────────────────────────────────────────────────────────────
if not st.session_state["running"]:
    frame_placeholder.markdown(
        "<div style='background:#131720; border:1px solid #1e2535; "
        "border-radius:12px; height:360px; display:flex; align-items:center; "
        "justify-content:center; color:#64748b; font-size:.95rem;'>"
        "▶ Press <b style='color:#00f5d4;'>Start</b> to begin inference</div>",
        unsafe_allow_html=True,
    )
    chart_placeholder.plotly_chart(
        build_bar_chart(Counter()),
        key="idle_metrics_chart",  
        width="stretch",           
        config={"displayModeBar": False},
    )
    kpi_frames.metric("Frames Processed", "—")
    kpi_detect.metric("Total Detections", "—")
    kpi_fps.metric("Avg FPS", "—")
    kpi_classes.metric("Active Classes", "—")

    table_placeholder.info("System Engine Offline. Press Start to initiate edge streaming processing pipelines.")