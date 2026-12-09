from datetime import datetime
import re 
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from agent import GridAgent, SarsaAgent
from env import GridWorld

direction_viz={"UP":"↑", "DOWN":"↓", "LEFT":"←", "RIGHT":"→"}
def visualize(world:GridWorld, agent:GridAgent|SarsaAgent, title="Learned Value Heatmap", save_path:str|None=None):
    rows, cols = world.max_length
    V = np.full((rows, cols), np.nan)
    labels=np.full((rows, cols), "", dtype=object)
    unvisited=[]
    for r in range(rows):
        for c in range(cols):
            if (r, c) in world.hazard_cells:
                labels[r, c]+="H\n"
            if (r, c) == world.start_cell:
                labels[r, c] += "S\n"
            if (r, c)==world.goal_cell:
                labels[r, c]+="G\n"
            elif (r, c) in world.wall_cells:
                labels[r, c]+='W\n'
            elif (r, c) in world.cliff_cells:
                labels[r, c]+="C\n"
            else:
                if (r, c) not in agent.q_table:
                    V[r, c]=None
                    unvisited.append((r, c))
                else:
                    V[r, c] = max(agent.q_table[(r, c)].values())
                    labels[r, c]+=direction_viz[max(agent.q_table[(r, c)].items(), key=lambda item: item[1])[0]]

    figsize = (7.5, 6.5) if rows >= 10 else (6, 5)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        V,
        cmap="viridis",
        linewidths=1.5,
        linecolor="white",
        cbar_kws={"label": "Max Q(s, a)"},
        ax=ax,
        annot=labels,
        fmt=""
    )
    gr, gc = world.goal_cell
    ax.text(gc + 0.5, gr + 0.5, "G", ha="center", va="center", color="black", fontweight="bold")
    for wr, wc in world.wall_cells:
        ax.text(wc + 0.5, wr + 0.5, "W", ha="center", va="center", color="black", fontweight="bold")
    for uv_r, uv_c in unvisited:
        ax.text(uv_c + 0.5, uv_r + 0.5, "UV", ha="center", va="center", color="black", fontweight="bold")
    ax.set_facecolor("#999999")
    ax.set_title(title)
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    state = world.reset()
    route = [state]
    for _ in range(world.max_steps):
        state, _, _, done, _ = world.step(agent.choose_action(state, explore=False))
        route.append(state)
        if done:
            break

    ax.plot(
        [c + 0.5 for _, c in route],
        [r + 0.5 for r, _ in route],
        color="#ff5733", linewidth=2.5, linestyle="--", alpha=0.85, zorder=2,
    )
    if save_path is not None:
        fig.savefig(save_path or f"image_results/{re.sub(r'[^a-zA-Z0-9]', '_', str(datetime.now()))}.png", dpi=300, bbox_inches="tight")
    plt.show()
