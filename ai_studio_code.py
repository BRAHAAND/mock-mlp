# mlp_dashboard.py
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

st.set_page_config(page_title="Multisensor MLP Lab", layout="wide")
st.title("Multisensor Inverse-Model MLP — Interactive Visual Lab")

FEATURES = ["code_T", "code_UV", "code_H"]
TARGETS = ["T_C", "UV_Wm2", "B_T"]
# 1-sigma total (noise + process variation) median floors from multisensor_data.py feasibility()
FEASIBILITY_MEDIAN = {"T_C": 2.95, "UV_Wm2": 3.17, "B_mT": 17.5}
FEASIBILITY_MAX = {"T_C": 6.59, "UV_Wm2": 10.5, "B_mT": 29.6}


@st.cache_data
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


def build_mlp(in_dim: int, out_dim: int, width: int, depth: int, act_name: str,
              use_layernorm: bool, dropout: float) -> nn.Module:
    acts = {"GELU": nn.GELU, "SiLU": nn.SiLU, "ReLU": nn.ReLU, "Tanh": nn.Tanh}
    layers = []
    d = in_dim
    for _ in range(depth):
        layers.append(nn.Linear(d, width))
        if use_layernorm:
            layers.append(nn.LayerNorm(width))
        layers.append(acts[act_name]())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = width
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def eval_splits(model, splits_tensors, y_mean, y_std, device):
    model.eval()
    metrics = {}
    with torch.no_grad():
        for name, (xb, yb_raw) in splits_tensors.items():
            pred_norm = model(xb.to(device)).cpu().numpy()
            pred_raw = pred_norm * y_std + y_mean
            err = pred_raw - yb_raw
            rmse = np.sqrt(np.mean(err ** 2, axis=0))
            yb_norm = (yb_raw - y_mean) / y_std
            std_mse = float(np.mean((pred_norm - yb_norm) ** 2))
            metrics[name] = {
                "loss": std_mse,
                "T_rmse": float(rmse[0]),
                "UV_rmse": float(rmse[1]),
                "B_mT_rmse": float(rmse[2] * 1000.0),
            }
    return metrics


def make_training_figure(hist_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Standardized MSE Loss (log scale)",
            "Temperature RMSE (°C) vs. Feasibility Floor",
            "UV Irradiance RMSE (W/m²) vs. Feasibility Floor",
            "Magnetic Field RMSE (mT) vs. Feasibility Floor",
        ),
    )
    split_styles = [
        ("train", "Train", "#1f77b4", "solid"),
        ("val", "Val (IID)", "#2ca02c", "solid"),
        ("holdout_r1", "Holdout R1 (T 300-350°C)", "#ff7f0e", "dash"),
        ("holdout_r2", "Holdout R2 (Hot/Bright Corner)", "#d62728", "dot"),
    ]

    for key, label, color, dash in split_styles:
        fig.add_trace(
            go.Scatter(x=hist_df["epoch"], y=hist_df[f"{key}_loss"], name=label,
                       legendgroup=key, line=dict(color=color, dash=dash)),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=hist_df["epoch"], y=hist_df[f"{key}_T_rmse"], name=label,
                       legendgroup=key, showlegend=False, line=dict(color=color, dash=dash)),
            row=1, col=2,
        )
        fig.add_trace(
            go.Scatter(x=hist_df["epoch"], y=hist_df[f"{key}_UV_rmse"], name=label,
                       legendgroup=key, showlegend=False, line=dict(color=color, dash=dash)),
            row=2, col=1,
        )
        fig.add_trace(
            go.Scatter(x=hist_df["epoch"], y=hist_df[f"{key}_B_mT_rmse"], name=label,
                       legendgroup=key, showlegend=False, line=dict(color=color, dash=dash)),
            row=2, col=2,
        )

    # Add theoretical noise + process-variation 1-sigma median floors
    for (row, col), floor_val in [
        ((1, 2), FEASIBILITY_MEDIAN["T_C"]),
        ((2, 1), FEASIBILITY_MEDIAN["UV_Wm2"]),
        ((2, 2), FEASIBILITY_MEDIAN["B_mT"]),
    ]:
        fig.add_hline(
            y=floor_val, line_dash="dashdot", line_color="gray",
            annotation_text=f"1σ floor ({floor_val})",
            annotation_position="bottom right", row=row, col=col,
        )

    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_layout(height=640, margin=dict(t=45, b=30, l=40, r=20),
                      legend=dict(orientation="h", yanchor="bottom", y=1.06, x=0))
    return fig


# ---------------- Sidebar Controls ----------------
with st.sidebar:
    st.header("Dataset & Architecture")
    csv_path = st.text_input("Dataset CSV path", value="multisensor_dataset.csv")
    depth = st.slider("Hidden layers", 1, 6, 3)
    width = st.select_slider("Hidden width", options=[32, 64, 128, 256, 512], value=128)
    act_name = st.selectbox("Activation", ["GELU", "SiLU", "ReLU", "Tanh"], index=0)
    use_ln = st.checkbox("LayerNorm", value=False)
    dropout = st.slider("Dropout", 0.0, 0.3, 0.0, step=0.05)

    st.header("Optimization")
    epochs = st.slider("Epochs", 10, 200, 60, step=10)
    batch_size = st.select_slider("Batch size", options=[64, 128, 256, 512, 1024], value=256)
    lr = st.select_slider("Learning rate", options=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2], value=3e-3)
    weight_decay = st.select_slider("Weight decay", options=[0.0, 1e-5, 1e-4, 1e-3], value=1e-4)
    plot_every = st.slider("Refresh plots every N epochs", 1, 10, 2)
    seed = st.number_input("Seed", value=7, step=1)

    train_btn = st.button("Train MLP", type="primary", use_container_width=True)

df = load_data(csv_path)

tab1, tab2, tab3 = st.tabs([
    "1. Live Training & Feasibility Floor",
    "2. OOD & Cross-Talk Residuals",
    "3. Weights & Interactive Probe",
])

# ---------------- Training Loop ----------------
if train_btn:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    h1 = df[(df["split"] == "test_holdout") & (df["region"] == 1)]
    h2 = df[(df["split"] == "test_holdout") & (df["region"] == 2)]

    x_mean = tr[FEATURES].to_numpy(np.float32).mean(axis=0)
    x_std = tr[FEATURES].to_numpy(np.float32).std(axis=0)
    y_mean = tr[TARGETS].to_numpy(np.float32).mean(axis=0)
    y_std = tr[TARGETS].to_numpy(np.float32).std(axis=0)

    def make_xy(sub_df):
        xn = (sub_df[FEATURES].to_numpy(np.float32) - x_mean) / x_std
        yr = sub_df[TARGETS].to_numpy(np.float32)
        return torch.tensor(xn), yr

    x_tr, y_tr_raw = make_xy(tr)
    y_tr_norm = torch.tensor((y_tr_raw - y_mean) / y_std)
    loader = DataLoader(TensorDataset(x_tr, y_tr_norm), batch_size=batch_size, shuffle=True)

    splits_eval = {
        "train": (x_tr, y_tr_raw),
        "val": make_xy(va),
        "holdout_r1": make_xy(h1),
        "holdout_r2": make_xy(h2),
    }

    model = build_mlp(3, 3, width, depth, act_name, use_ln, dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()

    with tab1:
        prog = st.progress(0)
        status_box = st.empty()
        chart_box = st.empty()

    history = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        grad_norms = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            grad_norms.append(float(gnorm))
            opt.step()
        sched.step()

        m = eval_splits(model, splits_eval, y_mean, y_std, device)
        row = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "grad_norm": float(np.mean(grad_norms))}
        for sname, vals in m.items():
            for k, v in vals.items():
                row[f"{sname}_{k}"] = v
        history.append(row)

        if ep % plot_every == 0 or ep == epochs:
            hist_df = pd.DataFrame(history)
            prog.progress(ep / epochs)
            status_box.info(
                f"Epoch {ep}/{epochs} ({time.time()-t0:.1f}s) | "
                f"Val RMSE → T: {m['val']['T_rmse']:.2f}°C, UV: {m['val']['UV_rmse']:.2f} W/m², B: {m['val']['B_mT_rmse']:.1f} mT | "
                f"Holdout R2 → T: {m['holdout_r2']['T_rmse']:.2f}°C, UV: {m['holdout_r2']['UV_rmse']:.2f} W/m², B: {m['holdout_r2']['B_mT_rmse']:.1f} mT"
            )
            chart_box.plotly_chart(make_training_figure(hist_df), use_container_width=True)

    # Save predictions on all non-train rows for interactive inspection
    model.eval()
    eval_df = df[df["split"] != "train"].copy()
    x_all = torch.tensor((eval_df[FEATURES].to_numpy(np.float32) - x_mean) / x_std).to(device)
    with torch.no_grad():
        pred_raw = model(x_all).cpu().numpy() * y_std + y_mean
    eval_df["pred_T"] = pred_raw[:, 0]
    eval_df["pred_UV"] = pred_raw[:, 1]
    eval_df["pred_B"] = pred_raw[:, 2]
    eval_df["err_T"] = eval_df["pred_T"] - eval_df["T_C"]
    eval_df["err_UV"] = eval_df["pred_UV"] - eval_df["UV_Wm2"]
    eval_df["err_B_mT"] = (eval_df["pred_B"] - eval_df["B_T"]) * 1000.0

    st.session_state["hist_df"] = pd.DataFrame(history)
    st.session_state["eval_df"] = eval_df
    st.session_state["model"] = model.cpu()
    st.session_state["scalers"] = (x_mean, x_std, y_mean, y_std)

# ---------------- Render Saved State Across Tabs ----------------
if "hist_df" in st.session_state:
    hist_df = st.session_state["hist_df"]
    eval_df = st.session_state["eval_df"]

    with tab1:
        if not train_btn:
            st.plotly_chart(make_training_figure(hist_df), use_container_width=True)
        diag_fig = make_subplots(rows=1, cols=2, subplot_titles=("Mean Gradient L2 Norm", "Learning Rate"))
        diag_fig.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["grad_norm"], name="grad_norm"), row=1, col=1)
        diag_fig.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["lr"], name="lr"), row=1, col=2)
        diag_fig.update_layout(height=280, margin=dict(t=35, b=20))
        st.plotly_chart(diag_fig, use_container_width=True)

    with tab2:
        c1, c2, c3, c4 = st.columns(4)
        split_pick = c1.multiselect("Splits", ["val", "test_iid", "test_holdout"], default=["test_iid", "test_holdout"])
        tag_pick = c2.multiselect("Saturation tag", [0, 1, 2], default=[0, 1, 2])
        target_ch = c3.selectbox("Channel", ["T_C", "UV_Wm2", "B_T"])
        color_by = c4.selectbox("Color points by", ["region", "tag", "T_C", "UV_Wm2", "B_T"])

        sub = eval_df[eval_df["split"].isin(split_pick) & eval_df["tag"].isin(tag_pick)]
        if len(sub) > 3500:
            sub = sub.sample(3500, random_state=7)

        err_col = {"T_C": "err_T", "UV_Wm2": "err_UV", "B_T": "err_B_mT"}[target_ch]
        pred_col = {"T_C": "pred_T", "UV_Wm2": "pred_UV", "B_T": "pred_B"}[target_ch]

        col_l, col_r = st.columns(2)
        with col_l:
            p_fig = px.scatter(
                sub, x=target_ch, y=pred_col, color=sub[color_by].astype(str) if color_by in ["region", "tag"] else color_by,
                hover_data=["id", "split", "region", "tag", "T_C", "UV_Wm2", "B_T", "code_T", "code_UV", "code_H"],
                title=f"Parity Plot: True vs Predicted ({target_ch})", opacity=0.6,
            )
            lo, hi = float(sub[target_ch].min()), float(sub[target_ch].max())
            p_fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color="black", dash="dash"))
            st.plotly_chart(p_fig, use_container_width=True)

        with col_r:
            x_axis_err = st.selectbox("Plot residual against:", ["T_C", "UV_Wm2", "B_T"], index=0)
            r_fig = px.scatter(
                sub, x=x_axis_err, y=err_col, color=sub[color_by].astype(str) if color_by in ["region", "tag"] else color_by,
                hover_data=["id", "split", "region", "tag", "T_C", "UV_Wm2", "B_T"],
                title=f"Cross-Talk Residual ({err_col}) vs {x_axis_err}", opacity=0.6,
            )
            r_fig.add_hline(y=0, line_dash="dash", line_color="black")
            st.plotly_chart(r_fig, use_container_width=True)

        st.subheader("RMSE Summary Table by Split & Region")
        summary = (
            eval_df.groupby(["split", "region"])
            .agg(
                n=("id", "count"),
                T_RMSE=("err_T", lambda s: np.sqrt(np.mean(s ** 2))),
                UV_RMSE=("err_UV", lambda s: np.sqrt(np.mean(s ** 2))),
                B_mT_RMSE=("err_B_mT", lambda s: np.sqrt(np.mean(s ** 2))),
            )
            .round(3)
        )
        st.dataframe(summary, use_container_width=True)

    with tab3:
        st.subheader("Interactive ADC-Code Probe")
        cT = st.slider("code_T", 347, 3031, 1817)
        cUV = st.slider("code_UV", 16, 3008, 1053)
        cH = st.slider("code_H", 567, 3572, 2048)

        x_mean, x_std, y_mean, y_std = st.session_state["scalers"]
        xn = torch.tensor(((np.array([cT, cUV, cH], dtype=np.float32) - x_mean) / x_std)[None, :])
        with torch.no_grad():
            out = st.session_state["model"](xn).numpy()[0] * y_std + y_mean

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted T_C", f"{out[0]:.2f} °C")
        m2.metric("Predicted UV_Wm2", f"{out[1]:.2f} W/m²")
        m3.metric("Predicted B_T", f"{out[2]:.4f} T ({out[2]*1000:.1f} mT)")

        st.subheader("Layer Weight Distributions (check for dead/saturated layers)")
        w_rows = []
        for idx, layer in enumerate(st.session_state["model"]):
            if isinstance(layer, nn.Linear):
                w = layer.weight.detach().numpy().ravel()
                w_rows.append(pd.DataFrame({"layer": f"Linear_{idx} ({layer.in_features}->{layer.out_features})", "weight": w}))
        w_df = pd.concat(w_rows, ignore_index=True)
        st.plotly_chart(px.violin(w_df, x="layer", y="weight", box=True), use_container_width=True)
else:
    with tab1:
        st.info("Configure your MLP in the sidebar and click **Train MLP** to watch live progress.")