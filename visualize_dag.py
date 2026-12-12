"""
visualize_dag.py
----------------
Generates a publication-quality image of the FailNet 24-node Bayesian Network DAG.
Uses Matplotlib and NetworkX with a hierarchical layered layout, distinct tier coloring,
custom styled node boxes, clear directed arrows, and an explanatory legend.

Outputs:
  - report/figures/failnet_dag.png (High-resolution 300 DPI image)
  - report/figures/failnet_dag.pdf (Vector format for reports/papers)
"""

import os
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import networkx as nx

# Ensure src/ is importable
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

try:
    from src.bn_structure import failnet_edges
except ImportError:
    # Standalone fallback definition of the 37 edges across 24 nodes
    failnet_edges = [
        ("Task_Complexity", "Required_Tool_Count"),
        ("Task_Complexity", "Planning_Complexity"),
        ("Required_Tool_Count", "Planning_Complexity"),
        ("Planning_Complexity", "Plan_Quality"),
        ("Base_Model_Capability", "Plan_Quality"),
        ("Instruction_Ambiguity", "Plan_Quality"),
        ("Task_Complexity", "Context_Window_Load"),
        ("Trajectory_Length", "Context_Window_Load"),
        ("Context_Window_Load", "Memory_Retrieval_Quality"),
        ("Plan_Quality", "Tool_Selection_Correctness"),
        ("Base_Model_Capability", "Tool_Selection_Correctness"),
        ("Tool_Selection_Correctness", "Tool_Argument_Validity"),
        ("Base_Model_Capability", "Tool_Argument_Validity"),
        ("Tool_Reliability", "Execution_Error_Occurred"),
        ("Tool_Argument_Validity", "Execution_Error_Occurred"),
        ("Execution_Error_Occurred", "Error_Recovery_Attempted"),
        ("Error_Recovery_Attempted", "Error_Recovery_Success"),
        ("Base_Model_Capability", "Error_Recovery_Success"),
        ("Environment_Volatility", "Error_Recovery_Success"),
        ("Memory_Retrieval_Quality", "Hallucination_Risk"),
        ("Base_Model_Capability", "Hallucination_Risk"),
        ("Plan_Quality", "Intermediate_Verification_Quality"),
        ("Base_Model_Capability", "Intermediate_Verification_Quality"),
        ("Multi_Agent_Coordination_Required", "Inter_Agent_Communication_Quality"),
        ("Base_Model_Capability", "Inter_Agent_Communication_Quality"),
        ("Multi_Agent_Coordination_Required", "Role_Assignment_Correctness"),
        ("Plan_Quality", "Role_Assignment_Correctness"),
        ("Task_Complexity", "Trajectory_Length"),
        ("Planning_Complexity", "Trajectory_Length"),
        ("Execution_Error_Occurred", "Task_Failure"),
        ("Error_Recovery_Success", "Task_Failure"),
        ("Hallucination_Risk", "Task_Failure"),
        ("Intermediate_Verification_Quality", "Task_Failure"),
        ("Inter_Agent_Communication_Quality", "Task_Failure"),
        ("Role_Assignment_Correctness", "Task_Failure"),
        ("Task_Failure", "Failure_Severity"),
        ("Human_Oversight_Present", "Failure_Severity"),
    ]

TIER_INFO = {
    "Tier 1: Root Causes": {
        "color": "#fee2e2",       # Soft red/rose background
        "border": "#dc2626",      # Strong red border
        "text_color": "#991b1b",
        "nodes": [
            "Task_Complexity",
            "Base_Model_Capability",
            "Instruction_Ambiguity",
            "Tool_Reliability",
            "Environment_Volatility",
            "Multi_Agent_Coordination_Required",
            "Human_Oversight_Present",
        ],
    },
    "Tier 2: Planning & Context": {
        "color": "#fef3c7",       # Warm amber background
        "border": "#d97706",      # Amber border
        "text_color": "#92400e",
        "nodes": [
            "Required_Tool_Count",
            "Planning_Complexity",
            "Plan_Quality",
            "Trajectory_Length",
            "Context_Window_Load",
            "Memory_Retrieval_Quality",
        ],
    },
    "Tier 3: Execution & Recovery": {
        "color": "#e0e7ff",       # Indigo background
        "border": "#4f46e5",      # Indigo border
        "text_color": "#3730a3",
        "nodes": [
            "Tool_Selection_Correctness",
            "Tool_Argument_Validity",
            "Execution_Error_Occurred",
            "Error_Recovery_Attempted",
            "Error_Recovery_Success",
        ],
    },
    "Tier 4: Verification & Hallucination": {
        "color": "#ede9fe",       # Violet background
        "border": "#7c3aed",      # Purple border
        "text_color": "#5b21b6",
        "nodes": [
            "Hallucination_Risk",
            "Intermediate_Verification_Quality",
        ],
    },
    "Tier 5: Multi-Agent Coordination": {
        "color": "#ccfbf1",       # Teal background
        "border": "#0d9488",      # Teal border
        "text_color": "#115e59",
        "nodes": [
            "Inter_Agent_Communication_Quality",
            "Role_Assignment_Correctness",
        ],
    },
    "Tier 6: Outcomes & Severity": {
        "color": "#dbeafe",       # Royal blue background
        "border": "#2563eb",      # Blue border
        "text_color": "#1e40af",
        "nodes": [
            "Task_Failure",
            "Failure_Severity",
        ],
    },
}

def generate_dag_image(
    output_png="report/figures/failnet_dag.png",
    output_pdf="report/figures/failnet_dag.pdf",
    dpi=300
):
    """Draws and saves the FailNet Bayesian Network DAG image."""
    # Build Directed Graph
    G = nx.DiGraph()
    G.add_edges_from(failnet_edges)

    # Hierarchical coordinates with ample spacing
    # x in [0, 100], y in [0, 114]
    positions = {
        # Tier 1: Root Causes (y = 88)
        "Task_Complexity": (8, 88),
        "Instruction_Ambiguity": (22, 88),
        "Base_Model_Capability": (42, 88),
        "Tool_Reliability": (62, 88),
        "Environment_Volatility": (76, 88),
        "Multi_Agent_Coordination_Required": (90, 88),

        # Tier 2: Planning & Context
        "Required_Tool_Count": (8, 72),
        "Planning_Complexity": (18, 59),
        "Trajectory_Length": (27, 74),
        "Plan_Quality": (23, 46),
        "Context_Window_Load": (42, 70),
        "Memory_Retrieval_Quality": (42, 57),

        # Tier 3: Execution & Recovery
        "Tool_Selection_Correctness": (56, 72),
        "Tool_Argument_Validity": (56, 58),
        "Execution_Error_Occurred": (68, 46),
        "Error_Recovery_Attempted": (71, 33),
        "Error_Recovery_Success": (73, 21),

        # Tier 4: Hallucination & Verification
        "Intermediate_Verification_Quality": (16, 31),
        "Hallucination_Risk": (35, 31),

        # Tier 5: Multi-Agent
        "Inter_Agent_Communication_Quality": (88, 68),
        "Role_Assignment_Correctness": (89, 50),

        # Tier 6: Outcomes & Direct Mitigators
        "Task_Failure": (48, 9),
        "Human_Oversight_Present": (92, 22),
        "Failure_Severity": (76, 9),
    }

    # Node coloring lookup
    node_styles = {}
    for tier_name, tier_data in TIER_INFO.items():
        for n in tier_data["nodes"]:
            node_styles[n] = tier_data

    fig, ax = plt.subplots(figsize=(20, 14), facecolor="#ffffff")
    ax.set_facecolor("#fafbfc")

    # Draw Subtle Tier Background Bands
    tier_bands = [
        (80, 96, "Tier 1: Root Causes (Exogenous)", "#fef2f2"),
        (40, 80, "Tier 2 & 3: Planning, Memory & Execution Pipeline", "#f8fafc"),
        (16, 40, "Tier 4 & 5: Failure Signals & Multi-Agent Coordination", "#f1f5f9"),
        (2, 16, "Tier 6: Final Failure & Severity Assessment", "#eff6ff"),
    ]
    for y_bot, y_top, label, bg in tier_bands:
        rect = patches.Rectangle(
            (1.5, y_bot), 97, y_top - y_bot,
            facecolor=bg, edgecolor="#e2e8f0",
            linestyle="--", linewidth=0.8, zorder=0, alpha=0.65,
        )
        ax.add_patch(rect)
        lbl_x = 22.0 if "Tier 6" in label else 2.5
        ax.text(
            lbl_x, y_top - 2.0, label,
            fontsize=9.5, fontweight="bold", color="#64748b",
            va="top", ha="left", style="italic", zorder=1
        )

    # Box sizes
    box_w = 9.2
    box_h = 4.3

    # Draw Edges (curved directed arrows with clean routing)
    for u, v in G.edges():
        ux, uy = positions[u]
        vx, vy = positions[v]

        dx = vx - ux
        dy = vy - uy

        # Gentle curvature to avoid arrow collisions
        rad = 0.07 if abs(dx) > 12 else 0.02
        if dx < 0:
            rad = -rad

        # Highlight causal arrows leading directly to Task_Failure and Failure_Severity
        if v == "Task_Failure":
            edge_color = "#dc2626"   # Bold Crimson
            edge_width = 1.9
            arrow_size = 13
            alpha = 0.90
        elif v == "Failure_Severity":
            edge_color = "#2563eb"   # Bold Blue
            edge_width = 1.9
            arrow_size = 13
            alpha = 0.90
        else:
            edge_color = "#64748b"   # Slate Gray
            edge_width = 1.25
            arrow_size = 10.5
            alpha = 0.78

        arrow = patches.FancyArrowPatch(
            (ux, uy), (vx, vy),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>",
            mutation_scale=arrow_size,
            color=edge_color,
            linewidth=edge_width,
            alpha=alpha,
            zorder=2,
            shrinkA=40,
            shrinkB=40,
        )
        ax.add_patch(arrow)

    # Draw Nodes as Rounded Fancy Bboxes
    for node in G.nodes():
        x, y = positions[node]
        style = node_styles.get(node, {
            "color": "#f1f5f9",
            "border": "#475569",
            "text_color": "#1e293b",
        })

        display_label = node.replace("_", "\n")

        # Emphasize key outcome targets
        is_key_target = node in ["Task_Failure", "Failure_Severity"]
        line_w = 2.6 if is_key_target else 1.5

        box = patches.FancyBboxPatch(
            (x - box_w / 2, y - box_h / 2),
            box_w, box_h,
            boxstyle="round,pad=0.5,rounding_size=1.2",
            facecolor=style["color"],
            edgecolor=style["border"],
            linewidth=line_w,
            zorder=3,
        )
        ax.add_patch(box)

        font_weight = "bold" if is_key_target else "semibold"
        font_size = 8.3 if len(node) > 23 else 9.0
        ax.text(
            x, y,
            display_label,
            ha="center", va="center",
            color=style["text_color"],
            fontsize=font_size,
            fontweight=font_weight,
            linespacing=1.1,
            zorder=4,
        )

    # Title & Subtitle Header placed neatly at the top
    plt.text(
        50, 102.5,
        "FailNet: Bayesian Failure Prediction & Intervention DAG (24 Nodes, 37 Edges)",
        ha="center", va="top",
        fontsize=16.5, fontweight="bold", color="#0f172a"
    )
    plt.text(
        50, 100.0,
        "Causal dependency structure modeling error propagation, agent coordination, and failure risk in Multi-Agent LLMs",
        ha="center", va="top",
        fontsize=10.5, color="#475569", style="italic"
    )

    # Network Tier Legend placed cleanly in the bottom-left corner
    legend_patches = []
    for tier_name, tier_data in TIER_INFO.items():
        patch = patches.Patch(
            facecolor=tier_data["color"],
            edgecolor=tier_data["border"],
            linewidth=1.4,
            label=f"{tier_name} ({len(tier_data['nodes'])} nodes)"
        )
        legend_patches.append(patch)

    legend = ax.legend(
        handles=legend_patches,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.025),
        title="Network Tiers",
        title_fontsize=9.5,
        ncol=1,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        framealpha=0.96,
        fontsize=8.5,
        handlelength=1.4,
        handletextpad=0.6,
        borderpad=0.8,
        labelspacing=0.55,
    )
    legend.get_title().set_fontweight("bold")
    legend.set_zorder(5)

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 105)
    ax.axis("off")

    plt.tight_layout()

    # Create target directories if needed
    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    
    # Save PNG and PDF
    plt.savefig(output_png, dpi=dpi, bbox_inches="tight")
    print(f"[OK] Saved high-resolution DAG image to: {output_png}")

    try:
        plt.savefig(output_pdf, bbox_inches="tight")
        print(f"[OK] Saved vector PDF DAG image to: {output_pdf}")
    except Exception as e:
        print(f"[!] Could not save PDF: {e}")

    plt.close()
    return output_png

if __name__ == "__main__":
    out_file = generate_dag_image()
    print("Done generating DAG visualization.")