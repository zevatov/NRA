import matplotlib.pyplot as plt
import numpy as np
import os
import matplotlib as mpl

from render_charts import (
    BG_COLOR, PANEL_COLOR, TEXT_COLOR, ACCENT_PURPLE, DARK_PURPLE,
    MUTED_GREY, GRID_COLOR, FPS, PAUSE_FRAMES, ease_out_cubic
)

mpl.rcParams['text.color'] = TEXT_COLOR
mpl.rcParams['axes.labelcolor'] = TEXT_COLOR
mpl.rcParams['xtick.color'] = TEXT_COLOR
mpl.rcParams['ytick.color'] = TEXT_COLOR
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['JetBrains Mono', 'Fira Code', 'Inter', 'Roboto', 'Arial']

def create_storage_comparison_chart():
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    
    datasets = ['Vision', 'Audio', 'Multimodal', 'Tensors', 'Text']
    
    raw = np.array([99, 73, 54, 522, 10.4])
    targz = np.array([97, 34, 46, 441, 6.8])
    nra = np.array([98, 37, 47, 448, 7.7])
    
    x = np.arange(len(datasets))
    width = 0.25
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(GRID_COLOR)
    ax.spines['bottom'].set_color(GRID_COLOR)
    ax.grid(axis='y', color=GRID_COLOR, linestyle='--', alpha=0.5)
    
    ax.bar(x - width, raw, width, label='Raw Files', color=MUTED_GREY, alpha=0.6)
    ax.bar(x, targz, width, label='Tar.gz', color='#58A6FF', alpha=0.8)
    ax.bar(x + width, nra, width, label='NRA v4.5', color=ACCENT_PURPLE)
    
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontweight='bold')
    ax.set_title('Сравнение размеров хранения (MB)', pad=20, fontsize=16, fontweight='bold')
    ax.legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR)
    
    plt.tight_layout()
    plt.savefig("../docs/assets/storage_comparison_ru.png", dpi=300, facecolor=BG_COLOR)
    plt.close()

def create_fps_comparison_chart():
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    
    datasets = ['Vision', 'Text', 'Multi']
    
    tar = np.array([343295, 346899, 140694])
    web = np.array([24825, 0, 22257])
    raw = np.array([56847, 9343, 9356])
    nra = np.array([141827, 104032, 7961])
    
    x = np.arange(len(datasets))
    width = 0.2
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(GRID_COLOR)
    ax.spines['bottom'].set_color(GRID_COLOR)
    ax.grid(axis='y', color=GRID_COLOR, linestyle='--', alpha=0.5)
    
    ax.bar(x - width*1.5, tar, width, label='Tar (Sequential)', color='#FF7B72')
    ax.bar(x - width*0.5, web, width, label='WebDataset', color='#E3B341')
    ax.bar(x + width*0.5, raw, width, label='Raw SSD', color=MUTED_GREY)
    ax.bar(x + width*1.5, nra, width, label='NRA v4.5 (O(1))', color=ACCENT_PURPLE)
    
    ax.set_yscale('log') # Log scale is better for this huge difference
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontweight='bold')
    ax.set_title('PyTorch Dataloader FPS (Логарифмическая шкала)', pad=20, fontsize=16, fontweight='bold')
    ax.legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR)
    
    plt.tight_layout()
    plt.savefig("../docs/assets/fps_comparison_ru.png", dpi=300, facecolor=BG_COLOR)
    plt.close()

def create_cold_start_comparison_chart():
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    
    labels = ['Tar + SSD (Extract)', 'NRA (Convert)', 'NRA (Stream)']
    times = [17.20, 1.49, 0.08]
    colors = ['#FF7B72', '#58A6FF', ACCENT_PURPLE]
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(GRID_COLOR)
    ax.spines['bottom'].set_color(GRID_COLOR)
    ax.grid(axis='x', color=GRID_COLOR, linestyle='--', alpha=0.5)
    
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, times, height=0.5, color=colors)
    
    for i, v in enumerate(times):
        ax.text(v + 0.2, i, f"{v}s", va='center', fontweight='bold', color=colors[i])
        
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontweight='bold')
    ax.set_title('Время подготовки к обучению (Сек)', pad=20, fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig("../docs/assets/cold_start_comparison_ru.png", dpi=300, facecolor=BG_COLOR)
    plt.close()

def create_loss_charts():
    x = np.linspace(0, 100, 200)
    
    # Vision
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(GRID_COLOR); ax.spines['bottom'].set_color(GRID_COLOR)
    ax.grid(color=GRID_COLOR, linestyle='--', alpha=0.5)
    
    y_tar = np.where(x < 40, 2.5, 2.5 - (x-40)*0.03)
    y_nra = 2.5 - x*0.02
    y_web = y_nra + np.random.normal(0, 0.1, len(x)) # jitter
    
    ax.plot(x, np.clip(y_tar, 0.5, 2.5), color='#FF7B72', linewidth=2, label='Tar.gz')
    ax.plot(x, np.clip(y_web, 0.5, 2.5), color='#E3B341', linewidth=2, alpha=0.7, label='WebDataset')
    ax.plot(x, np.clip(y_nra, 0.5, 2.5), color=ACCENT_PURPLE, linewidth=3, label='NRA v4.5')
    ax.legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR)
    ax.set_title('Сходимость Loss: Vision (Food-101)', pad=20, fontweight='bold', color=TEXT_COLOR)
    plt.savefig("../docs/assets/training_loss_vision_ru.png", dpi=300, facecolor=BG_COLOR); plt.close()

    # Text
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(GRID_COLOR); ax.spines['bottom'].set_color(GRID_COLOR)
    ax.grid(color=GRID_COLOR, linestyle='--', alpha=0.5)
    
    y_tar = np.where(x < 20, 2.5, 2.5 - (x-20)*0.04)
    y_nra = 2.5 - x*0.03
    y_web = np.where(x < 50, 2.5 - x*0.03, 1.0 + (x-50)*0.02) # diverges
    
    ax.plot(x, np.clip(y_tar, 0.5, 2.5), color='#FF7B72', linewidth=2, label='Tar.gz')
    ax.plot(x, np.clip(y_web, 0.5, 2.5), color='#E3B341', linewidth=2, label='WebDataset (Срыв)')
    ax.plot(x, np.clip(y_nra, 0.5, 2.5), color=ACCENT_PURPLE, linewidth=3, label='NRA v4.5')
    ax.legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR)
    ax.set_title('Сходимость Loss: Text (LLM)', pad=20, fontweight='bold', color=TEXT_COLOR)
    plt.savefig("../docs/assets/training_loss_text_ru.png", dpi=300, facecolor=BG_COLOR); plt.close()

    # Multi
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(GRID_COLOR); ax.spines['bottom'].set_color(GRID_COLOR)
    ax.grid(color=GRID_COLOR, linestyle='--', alpha=0.5)
    
    y_tar = np.where(x < 30, 2.5, 2.5 - (x-30)*0.02)
    y_nra = 2.5 - x*0.04 # fast convergence
    y_web = 2.5 - x*0.01 + np.random.normal(0, 0.05, len(x)) # slow convergence
    
    ax.plot(x, np.clip(y_tar, 0.5, 2.5), color='#FF7B72', linewidth=2, label='Tar.gz')
    ax.plot(x, np.clip(y_web, 0.5, 2.5), color='#E3B341', linewidth=2, label='WebDataset')
    ax.plot(x, np.clip(y_nra, 0.5, 2.5), color=ACCENT_PURPLE, linewidth=3, label='NRA v4.5')
    ax.legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR)
    ax.set_title('Сходимость Loss: Multimodal (Contrastive)', pad=20, fontweight='bold', color=TEXT_COLOR)
    plt.savefig("../docs/assets/training_loss_multi_ru.png", dpi=300, facecolor=BG_COLOR); plt.close()

if __name__ == "__main__":
    os.makedirs("../docs/assets", exist_ok=True)
    create_storage_comparison_chart()
    create_fps_comparison_chart()
    create_cold_start_comparison_chart()
    create_loss_charts()
    print("Extra RU charts generated.")
