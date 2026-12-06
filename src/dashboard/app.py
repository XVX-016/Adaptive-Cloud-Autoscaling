"""Streamlit dashboard for Safe Multi-Objective RL Cloud Autoscaling."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.dashboard.utils import (
    POLICY_COLORS,
    RL_POLICIES,
    available_seeds,
    best_seed_for_policy,
    load_config_cached,
    load_csv_cached,
    load_json_cached,
    load_learning_curves,
    run_episode,
)

st.set_page_config(page_title="RL Cloud Autoscaler", layout="wide")
st.title("Safe Multi-Objective RL for Adaptive Cloud Autoscaling")

config = load_config_cached("configs/config.yaml")
if config is None:
    st.error("Missing `configs/config.yaml`. Cannot start dashboard.")
    st.stop()

per_seed_df = load_csv_cached("results/logs/final_results_per_seed.csv")
final_df = load_csv_cached("results/logs/final_results.csv")

# --- Sidebar Controls ---
st.sidebar.header("Simulation Controls")
mode = st.sidebar.radio("Mode", ["train", "unseen"], index=0)
eval_seed = int(st.sidebar.number_input("Eval seed", min_value=0, value=100, step=1))

has_stable = bool(available_seeds("DQN_stable") or available_seeds("PPO_stable"))
use_stable = st.sidebar.toggle("Include stable models", value=True) if has_stable else False

policy_options = ["Threshold (tuned)", "DQN", "PPO"]
if has_stable and use_stable:
    policy_options.extend(["DQN_stable", "PPO_stable"])

selected_policies = st.sidebar.multiselect(
    "Policies to compare",
    options=policy_options,
    default=[p for p in ["Threshold (tuned)", "DQN", "PPO"] if p in policy_options],
)

model_seeds: dict[str, int | None] = {}
for pol in selected_policies:
    if pol in RL_POLICIES:
        seeds = available_seeds(pol)
        if not seeds:
            st.sidebar.warning(f"No trained models found for {pol}.")
            model_seeds[pol] = None
        else:
            default_seed = best_seed_for_policy(pol, per_seed_df, seeds)
            idx = seeds.index(default_seed) if default_seed in seeds else 0
            model_seeds[pol] = st.sidebar.selectbox(
                f"{pol} model seed", options=seeds, index=idx, key=f"seed_{pol}"
            )

tab_sim, tab_res, tab_lc, tab_trade, tab_about = st.tabs(
    ["Live simulation", "Results", "Learning curves", "Trade-offs", "About"]
)

# --- Tab 1: Live simulation ---
with tab_sim:
    if not selected_policies:
        st.info("Select at least one policy in the sidebar.")
    else:
        traces: dict[str, pd.DataFrame] = {}
        summaries: dict[str, dict[str, float]] = {}
        for pol in selected_policies:
            res = run_episode(pol, eval_seed, mode, config, model_seeds.get(pol))
            if res is not None:
                traces[pol], summaries[pol] = res

        if not traces:
            st.warning("No runnable policies found (check missing model files).")
        else:
            max_step = max(len(df) for df in traces.values())
            col_sl, col_btn = st.columns([5, 1])
            step_limit = col_sl.slider("Step", 1, max_step, max_step, key="sim_step")
            replay = col_btn.button("Replay", use_container_width=True)

            chart_slot = st.empty()

            def _render_sim_charts(limit: int) -> None:
                fig = make_subplots(
                    rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                    subplot_titles=("Workload (req/step)", "Active VMs", "Latency (ms)"),
                )
                first_df = next(iter(traces.values())).iloc[:limit]
                fig.add_trace(
                    go.Scatter(x=first_df["step"], y=first_df["load"], name="Load", line=dict(color="#CCCCCC")),
                    row=1, col=1,
                )
                for pol, df in traces.items():
                    sub = df.iloc[:limit]
                    color = POLICY_COLORS.get(pol, "#888888")
                    fig.add_trace(
                        go.Scatter(x=sub["step"], y=sub["vm_count"], name=pol, line=dict(color=color)),
                        row=2, col=1,
                    )
                    fig.add_trace(
                        go.Scatter(x=sub["step"], y=sub["latency"], name=pol, line=dict(color=color), showlegend=False),
                        row=3, col=1,
                    )
                sla_thr = float(config["env"]["sla_latency_threshold"])
                fig.add_hline(y=sla_thr, line_dash="dash", line_color="red", annotation_text="SLA Limit", row=3, col=1)
                fig.update_layout(height=620, margin=dict(t=40, b=20))
                chart_slot.plotly_chart(fig, use_container_width=True)

            if replay:
                for s in range(20, max_step + 1, 20):
                    _render_sim_charts(s)
                    time.sleep(0.05)
                _render_sim_charts(max_step)
            else:
                _render_sim_charts(step_limit)

            st.subheader("Episode Metrics")
            for pol, summ in summaries.items():
                c0, c1, c2, c3, c4 = st.columns(5)
                c0.markdown(f"**{pol}**")
                c1.metric("Total Cost", f"{summ['total_cost']:.1f}")
                c2.metric("Avg Latency", f"{summ['avg_latency']:.1f} ms")
                c3.metric("SLA Violation %", f"{summ['sla_violation_pct']:.2f}%")
                c4.metric("Scaling Actions", f"{summ['scaling_actions']}")

# --- Tab 2: Results ---
with tab_res:
    if final_df is None:
        st.warning("`results/logs/final_results.csv` not found.")
    else:
        st.download_button(
            "Download final_results.csv",
            data=final_df.to_csv(index=False).encode("utf-8"),
            file_name="final_results.csv",
            mime="text/csv",
        )

        def _highlight_sat(row: pd.Series) -> list[str]:
            ok = bool(row.get("constraint_satisfied", False))
            bg = "background-color: rgba(0, 204, 150, 0.15)" if ok else ""
            return [bg] * len(row)

        sections = [
            ("Train", final_df[(final_df["mode"] == "train") & (~final_df["policy"].str.contains("no safety|stable", case=False))]),
            ("Unseen", final_df[(final_df["mode"] == "unseen") & (~final_df["policy"].str.contains("no safety|stable", case=False))]),
            ("Ablation (no safety)", final_df[final_df["policy"].str.contains("no safety", case=False)]),
            ("Stable", final_df[final_df["policy"].str.contains("stable", case=False)]),
        ]
        for title, sub_df in sections:
            st.subheader(title)
            if sub_df.empty:
                st.info(f"No rows for {title}.")
            else:
                st.dataframe(sub_df.style.apply(_highlight_sat, axis=1), use_container_width=True)

# --- Tab 3: Learning curves ---
with tab_lc:
    curves = load_learning_curves("results/logs")
    if not curves:
        st.warning("No training evaluation CSVs found in `results/logs/`.")
    else:
        fig_lc = go.Figure()
        for pol, cdf in curves.items():
            color = POLICY_COLORS.get(pol, "#888888")
            x = cdf["timestep"]
            y = cdf["mean"]
            std = cdf["std"]
            fig_lc.add_trace(go.Scatter(x=x, y=y + std, mode="lines", line=dict(width=0), showlegend=False))
            fig_lc.add_trace(
                go.Scatter(
                    x=x, y=y - std, mode="lines", line=dict(width=0),
                    fill="tonexty", fillcolor="rgba(128,128,128,0.15)", showlegend=False,
                )
            )
            fig_lc.add_trace(go.Scatter(x=x, y=y, mode="lines", name=pol, line=dict(color=color, width=2)))

        best_base = load_json_cached("results/logs/best_baseline.json")
        if best_base and "mean_reward" in best_base:
            fig_lc.add_hline(
                y=float(best_base["mean_reward"]), line_dash="dash",
                line_color=POLICY_COLORS["Threshold (tuned)"], annotation_text="Tuned Baseline",
            )
        fig_lc.update_layout(
            title="Learning Curves (Mean +/- Std across seeds)",
            xaxis_title="Timestep", yaxis_title="Mean Eval Reward", height=480,
        )
        st.plotly_chart(fig_lc, use_container_width=True)

# --- Tab 4: Trade-offs ---
with tab_trade:
    if per_seed_df is None or final_df is None:
        st.warning("Missing `final_results.csv` or `final_results_per_seed.csv`.")
    else:
        sub_seeds = per_seed_df[per_seed_df["mode"] == mode]
        base_row = final_df[(final_df["mode"] == mode) & (final_df["policy"] == "Threshold")]
        c1, c2 = st.columns(2)
        for col, (x_col, y_col, title) in zip(
            [c1, c2],
            [
                ("avg_cost", "sla_violation_pct", "Cost vs SLA Violation %"),
                ("scaling_actions", "avg_cost", "Scaling Actions vs Cost"),
            ],
        ):
            fig_t = go.Figure()
            for pol, grp in sub_seeds.groupby("policy"):
                fig_t.add_trace(
                    go.Scatter(
                        x=grp[x_col], y=grp[y_col], mode="markers", name=pol,
                        marker=dict(size=10, color=POLICY_COLORS.get(pol, "#888888")),
                        text=grp["model"],
                    )
                )
            if not base_row.empty:
                bx = base_row[base_row["metric"] == x_col]["mean"].values
                by = base_row[base_row["metric"] == y_col]["mean"].values
                if len(bx) and len(by):
                    fig_t.add_trace(
                        go.Scatter(
                            x=bx, y=by, mode="markers", name="Threshold (tuned)",
                            marker=dict(size=16, symbol="star", color=POLICY_COLORS["Threshold (tuned)"]),
                        )
                    )
            fig_t.update_layout(title=title, xaxis_title=x_col, yaxis_title=y_col, height=420)
            col.plotly_chart(fig_t, use_container_width=True)

# --- Tab 5: About ---
with tab_about:
    st.subheader("Project Goal")
    st.write(
        "Train RL agents (DQN, PPO) to autoscale cloud VMs under non-stationary workloads, "
        "balancing cost, latency, and SLA violations, and beat a rule-based threshold autoscaler."
    )
    st.subheader("Environment Specification")
    env_cfg = config["env"]
    rew_cfg = config["reward"]
    st.markdown(
        f"- **State**: `[cpu_util, queue_len, vm_count, time_of_day, recent_load_trend]`\n"
        f"- **Actions**: `0 = scale down`, `1 = no-op`, `2 = scale up`\n"
        f"- **VM range**: `{env_cfg['min_vms']}` to `{env_cfg['max_vms']}`, startup delay `{env_cfg['startup_delay']}` steps, episode length `{env_cfg['episode_len']}` steps\n"
        f"- **SLA threshold**: `{env_cfg['sla_latency_threshold']}` ms (< 5% violation rate target)\n"
        f"- **Reward weights** (from `configs/config.yaml`): `w_cost = {rew_cfg['w_cost']}`, `w_latency = {rew_cfg['w_latency']}`, `w_sla = {rew_cfg['w_sla']}`, `sla_penalty = {rew_cfg['sla_penalty']}`, `w_scale = {rew_cfg['w_scale']}`"
    )
    st.subheader("Limitations")
    st.markdown(
        "- simulated workload, not real cloud traces\n"
        "- agents exceed the 5% SLA limit on the unseen workload\n"
        "- baseline tuned by grid search on the same workload family\n"
        "- results are from 5 training seeds; the ablation used 3"
    )
