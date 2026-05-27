import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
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

# Helper to save
def save_chart(fig, update_fn, formats_count, out_path, animated):
    if animated:
        # standard 20 frames per format
        total_anim_frames = 20 * formats_count
        anim = FuncAnimation(fig, update_fn, frames=total_anim_frames + PAUSE_FRAMES, interval=1000/FPS, blit=False)
        anim.save(out_path + ".gif", writer=PillowWriter(fps=FPS))
    else:
        # just call update_fn with the last frame
        print(f"Calling update_fn for {out_path}...")
        update_fn(20 * formats_count + 1)
        print(f"Calling savefig for {out_path}...")
        plt.savefig(out_path + ".png", dpi=300, facecolor=BG_COLOR, transparent=False)
        print(f"Done savefig for {out_path}...")
    plt.close(fig)

def create_storage_chart(lang="en", animated=True):
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    
    datasets = ['A_Versioned (Text)', 'B_Augmented (Mix)', 'C_Random (Bin)']
    if lang == "ru":
        datasets = ['A_Versioned (Текст)', 'B_Augmented (Микс)', 'C_Random (Бинарники)']
    
    # Data sizes in MB
    raw_s3 = np.array([95, 46, 336])
    tar_gz = np.array([2.3, 44, 325])
    nra = np.array([1.1, 46, 334])
    
    x = np.arange(len(datasets))
    width = 0.25
    
    # Hide spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(GRID_COLOR)
    ax.spines['bottom'].set_color(GRID_COLOR)
    ax.grid(axis='x', color=GRID_COLOR, linestyle='--', alpha=0.5)
    
    bars1 = ax.barh(x - width, [0]*3, width, label='S3 Raw', color=MUTED_GREY, alpha=0.6)
    bars2 = ax.barh(x, [0]*3, width, label='Tar.gz', color='#58A6FF', alpha=0.8) # Bright Blue
    bars3 = ax.barh(x + width, [0]*3, width, label='NRA v4.5', color=ACCENT_PURPLE)
    
    # Texts
    t1 = [ax.text(0, x[i] - width, "", ha='left', va='center', color=MUTED_GREY, fontweight='bold', fontsize=9) for i in range(3)]
    t2 = [ax.text(0, x[i], "", ha='left', va='center', color='#58A6FF', fontweight='bold', fontsize=9) for i in range(3)]
    t3 = [ax.text(0, x[i] + width, "", ha='left', va='center', color=ACCENT_PURPLE, fontweight='bold', fontsize=9) for i in range(3)]

    ax.set_yticks(x)
    ax.set_yticklabels(datasets, fontweight='bold')
    ax.invert_yaxis()
    ax.set_xlim(0, 400)
    
    title = 'Storage Efficiency (MB)' if lang == "en" else 'Эффективность Сжатия (МБ)'
    ax.set_title(title, pad=20, fontsize=16, fontweight='bold')
    ax.legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR)
    
    def update(frame):
        # animate sequentially: S3 -> Tar -> NRA
        # frame 0-20: S3
        # frame 20-40: Tar
        # frame 40-60: NRA
        prog1 = min(1.0, max(0.0, frame / 20.0))
        prog2 = min(1.0, max(0.0, (frame - 20) / 20.0))
        prog3 = min(1.0, max(0.0, (frame - 40) / 20.0))
        
        prog1 = ease_out_cubic(prog1)
        prog2 = ease_out_cubic(prog2)
        prog3 = ease_out_cubic(prog3)
        
        for i in range(3):
            v1 = raw_s3[i] * prog1
            v2 = tar_gz[i] * prog2
            v3 = nra[i] * prog3
            bars1[i].set_width(v1)
            bars2[i].set_width(v2)
            bars3[i].set_width(v3)
            if prog1 > 0.5: t1[i].set_position((v1 + 5, x[i] - width)); t1[i].set_text(f"{raw_s3[i]} MB")
            if prog2 > 0.5: t2[i].set_position((v2 + 5, x[i])); t2[i].set_text(f"{tar_gz[i]} MB")
            if prog3 > 0.5: t3[i].set_position((v3 + 5, x[i] + width)); t3[i].set_text(f"{nra[i]} MB")
        
        return list(bars1) + list(bars2) + list(bars3) + t1 + t2 + t3

    suffix = "" if lang == "en" else "_ru"
    save_chart(fig, update, 3, f"../docs/assets/storage{suffix}", animated)


def create_latency_chart(lang="en", animated=True):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG_COLOR)
    fig.patch.set_facecolor(BG_COLOR)
    
    formats = ['S3 Parallel', 'Tarball', 'WebDataset', 'NRA v4.5']
    
    # Data
    batch = np.array([1.80, 1.44, 0.50, 0.42])
    needle = np.array([0.16, 1.34, 0.80, 0.17])
    
    y_pos = np.arange(len(formats))
    
    for ax in (ax1, ax2):
        ax.set_facecolor(BG_COLOR)
        ax.set_yticks(y_pos)
        labels = ax.set_yticklabels(formats, fontweight='bold', fontsize=12)
        for i, label in enumerate(labels):
            label.set_color(ACCENT_PURPLE if formats[i] == 'NRA v4.5' else MUTED_GREY)
        ax.invert_yaxis()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color(GRID_COLOR)
        ax.spines['bottom'].set_color(GRID_COLOR)
        ax.grid(axis='x', color=GRID_COLOR, linestyle='--', alpha=0.5)
        
    t1 = 'Batch Loading 1000 files (sec)' if lang == "en" else 'Загрузка 1000 файлов (Сек)'
    t2 = 'Extract 5 Random Files (sec)' if lang == "en" else 'Извлечение 5 случайных файлов (Сек)'
    
    ax1.set_title(t1, pad=20, fontsize=16, fontweight='bold')
    ax2.set_title(t2, pad=20, fontsize=16, fontweight='bold')
    
    ax1.set_xlim(0, 2.0)
    ax2.set_xlim(0, 1.5)
    
    bars1 = ax1.barh(y_pos, [0]*4, height=0.5, color=MUTED_GREY)
    bars2 = ax2.barh(y_pos, [0]*4, height=0.5, color=MUTED_GREY)
    
    texts1 = [ax1.text(0, y_pos[i], "", va='center', color=MUTED_GREY, fontweight='bold') for i in range(4)]
    texts2 = [ax2.text(0, y_pos[i], "", va='center', color=MUTED_GREY, fontweight='bold') for i in range(4)]
    
    bars1[-1].set_color(ACCENT_PURPLE); texts1[-1].set_color(ACCENT_PURPLE)
    bars2[-1].set_color(ACCENT_PURPLE); texts2[-1].set_color(ACCENT_PURPLE)
    
    def update(frame):
        prog = min(1.0, max(0.0, frame / 40.0)) # animate all at once
        prog = ease_out_cubic(prog)
        for i in range(4):
            v1 = batch[i] * prog
            v2 = needle[i] * prog
            bars1[i].set_width(v1)
            bars2[i].set_width(v2)
            if prog > 0.5:
                texts1[i].set_position((v1 + 0.05, y_pos[i]))
                texts1[i].set_text(f"{batch[i]}s")
                texts2[i].set_position((v2 + 0.05, y_pos[i]))
                texts2[i].set_text(f"{needle[i]}s")
        return list(bars1) + list(bars2) + texts1 + texts2

    suffix = "" if lang == "en" else "_ru"
    save_chart(fig, update, 2, f"../docs/assets/latency{suffix}", animated)


def create_pytorch_fps_chart(lang="en", animated=True):
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    
    formats = ['Raw Disk', 'NRA v4.5']
    fps = np.array([56847, 141827])
    
    y_pos = np.arange(len(formats))
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(GRID_COLOR)
    ax.spines['bottom'].set_color(GRID_COLOR)
    ax.grid(axis='x', color=GRID_COLOR, linestyle='--', alpha=0.5)
    
    ax.set_yticks(y_pos)
    labels = ax.set_yticklabels(formats, fontweight='bold', fontsize=14)
    labels[0].set_color('#E3B341') # Orange/Yellow
    labels[1].set_color(ACCENT_PURPLE)
    
    ax.set_xlim(0, 160000)
    
    title = 'PyTorch Dataloader Random Access (Images/sec)' if lang == "en" else 'PyTorch Dataloader Random Access (Images/sec)'
    ax.set_title(title, pad=20, fontsize=16, fontweight='bold')
    
    bars = ax.barh(y_pos, [0]*2, height=0.5, color=['#E3B341', ACCENT_PURPLE])
    texts = [ax.text(0, y_pos[i], "", va='center', color=['#E3B341', ACCENT_PURPLE][i], fontweight='bold', fontsize=12) for i in range(2)]
    
    def update(frame):
        prog = ease_out_cubic(min(1.0, max(0.0, frame / 30.0)))
        for i in range(2):
            v = fps[i] * prog
            bars[i].set_width(v)
            if prog > 0.5:
                texts[i].set_position((v + 2000, y_pos[i]))
                texts[i].set_text(f"{fps[i]:,}")
        return list(bars) + texts

    suffix = "" if lang == "en" else "_ru"
    save_chart(fig, update, 1.5, f"../docs/assets/pytorch_throughput{suffix}", animated)


def create_cold_start_chart(lang="en", animated=True):
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    
    formats = ['Tar.gz Unpack', 'NRA Convert']
    times = np.array([8.35, 0.71])
    
    y_pos = np.arange(len(formats))
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(GRID_COLOR)
    ax.spines['bottom'].set_color(GRID_COLOR)
    ax.grid(axis='x', color=GRID_COLOR, linestyle='--', alpha=0.5)
    
    ax.set_yticks(y_pos)
    labels = ax.set_yticklabels(formats, fontweight='bold', fontsize=12)
    labels[0].set_color('#FF7B72') # Red
    labels[1].set_color(ACCENT_PURPLE)
    
    ax.set_xlim(0, 10.0)
    
    title = 'End-to-End Migration: Cold Start Time (sec)' if lang == "en" else 'Время Холодного Старта / Миграции (Сек)'
    ax.set_title(title, pad=20, fontsize=16, fontweight='bold')
    
    bars = ax.barh(y_pos, [0]*2, height=0.4, color=['#FF7B72', ACCENT_PURPLE])
    texts = [ax.text(0, y_pos[i], "", va='center', color=['#FF7B72', ACCENT_PURPLE][i], fontweight='bold', fontsize=12) for i in range(2)]
    
    def update(frame):
        prog = ease_out_cubic(min(1.0, max(0.0, frame / 30.0)))
        for i in range(2):
            v = times[i] * prog
            bars[i].set_width(v)
            if prog > 0.5:
                texts[i].set_position((v + 0.2, y_pos[i]))
                texts[i].set_text(f"{times[i]}s")
        return list(bars) + texts

    suffix = "" if lang == "en" else "_ru"
    save_chart(fig, update, 1.5, f"../docs/assets/end_to_end_migration{suffix}", animated)


def create_cloud_streaming_chart(lang="en", animated=True):
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    
    formats = ['Classic (Tar.gz)', 'WebDataset', 'NRA v4.5']
    times = np.array([425.28, 0.50, 0.60])
    
    y_pos = np.arange(len(formats))
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(GRID_COLOR)
    ax.spines['bottom'].set_color(GRID_COLOR)
    ax.grid(axis='x', color=GRID_COLOR, linestyle='--', alpha=0.5)
    
    ax.set_yticks(y_pos)
    labels = ax.set_yticklabels(formats, fontweight='bold', fontsize=12)
    labels[0].set_color('#FF7B72') # Red
    labels[1].set_color('#E3B341') # Yellow
    labels[2].set_color(ACCENT_PURPLE)
    
    ax.set_xlim(0, 500)
    
    title = 'Cloud Streaming: Time to First Batch (sec)' if lang == "en" else 'Облачный Стриминг: Time to First Batch (Сек)'
    ax.set_title(title, pad=20, fontsize=16, fontweight='bold')
    
    bars = ax.barh(y_pos, [0]*3, height=0.4, color=['#FF7B72', '#E3B341', ACCENT_PURPLE])
    texts = [ax.text(0, y_pos[i], "", va='center', color=['#FF7B72', '#E3B341', ACCENT_PURPLE][i], fontweight='bold', fontsize=12) for i in range(3)]
    
    def update(frame):
        prog = ease_out_cubic(min(1.0, max(0.0, frame / 30.0)))
        for i in range(3):
            v = times[i] * prog
            bars[i].set_width(v)
            if prog > 0.5:
                texts[i].set_position((v + 5, y_pos[i]))
                texts[i].set_text(f"{times[i]}s")
        return list(bars) + texts

    suffix = "" if lang == "en" else "_ru"
    save_chart(fig, update, 1.5, f"../docs/assets/cloud_streaming{suffix}", animated)


def create_random_access_penalty_chart(lang="en", animated=True):
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(GRID_COLOR)
    ax.spines['bottom'].set_color(GRID_COLOR)
    ax.grid(color=GRID_COLOR, linestyle='--', alpha=0.5)
    
    x = np.linspace(0, 15000, 100)
    y_tar = x * 0.1 # linear O(N) penalty up to 1500ms
    y_nra = np.ones_like(x) * 1.0 # constant O(1)
    
    ax.set_xlim(0, 15000)
    ax.set_ylim(0, 1600)
    
    ax.set_xlabel('File Index (Position in Archive)' if lang == "en" else 'Индекс файла (Позиция в архиве)', fontweight='bold')
    ax.set_ylabel('Search Time (ms)' if lang == "en" else 'Время поиска (мс)', fontweight='bold')
    
    title = 'Random Access Penalty: O(N) vs O(1)' if lang == "en" else 'Штраф Случайного Доступа: O(N) против O(1)'
    ax.set_title(title, pad=20, fontsize=16, fontweight='bold')
    
    line1, = ax.plot([], [], color='#FF7B72', linewidth=3, label='Classic (Tar.gz)')
    line2, = ax.plot([], [], color=ACCENT_PURPLE, linewidth=3, label='NRA v4.5')
    
    ax.legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR)
    
    def update(frame):
        prog = min(1.0, max(0.0, frame / 40.0))
        idx = int(prog * len(x))
        if idx > 0:
            line1.set_data(x[:idx], y_tar[:idx])
            line2.set_data(x[:idx], y_nra[:idx])
        return [line1, line2]

    suffix = "" if lang == "en" else "_ru"
    save_chart(fig, update, 2, f"../docs/assets/random_access_penalty{suffix}", animated)


def create_training_loss_chart(lang="en", animated=True):
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(GRID_COLOR)
    ax.spines['bottom'].set_color(GRID_COLOR)
    ax.grid(color=GRID_COLOR, linestyle='--', alpha=0.5)
    
    x = np.linspace(0, 500, 200)
    
    # Tar.gz: flat at 2.5 until 425s, then drops to 0.5 by 500s
    y_tar = np.where(x < 425, 2.5, 2.5 - (x - 425) * (2.0 / 75.0))
    y_tar = np.clip(y_tar, 0.5, 2.5)
    
    # NRA: drops from 2.5 to 0.5 between 0 and 75s
    y_nra = np.where(x < 75, 2.5 - x * (2.0 / 75.0), 0.5)
    y_nra = np.clip(y_nra, 0.5, 2.5)
    
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 3.0)
    
    ax.set_xlabel('Wall-clock Time (sec)' if lang == "en" else 'Реальное время (Сек)', fontweight='bold')
    ax.set_ylabel('Training Loss' if lang == "en" else 'Loss (Ошибка)', fontweight='bold')
    
    title = 'End-to-End PyTorch Training Loss (Cloud S3)' if lang == "en" else 'Сходимость обучения PyTorch из Облака'
    ax.set_title(title, pad=20, fontsize=16, fontweight='bold')
    
    line1, = ax.plot([], [], color='#FF7B72', linewidth=3, label='Classic (Tar.gz)')
    line2, = ax.plot([], [], color=ACCENT_PURPLE, linewidth=3, label='NRA v4.5')
    
    ax.legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR)
    
    # Add annotation for Tar dead time
    ann = ax.annotate('Dead time (Downloading + Unpacking)', xy=(200, 2.5), xytext=(200, 2.8),
                arrowprops=dict(facecolor='#FF7B72', shrink=0.05, edgecolor='#FF7B72'),
                ha='center', color='#FF7B72', fontweight='bold', alpha=0)
    
    def update(frame):
        prog = min(1.0, max(0.0, frame / 60.0))
        idx = int(prog * len(x))
        if idx > 0:
            line1.set_data(x[:idx], y_tar[:idx])
            line2.set_data(x[:idx], y_nra[:idx])
            
        if prog > 0.5:
            ann.set_alpha((prog - 0.5) * 2)
            
        return [line1, line2, ann]

    suffix = "" if lang == "en" else "_ru"
    save_chart(fig, update, 3, f"../docs/assets/training_loss_time{suffix}", animated)


if __name__ == "__main__":
    os.makedirs("../docs/assets", exist_ok=True)
    
    for lang in ["en", "ru"]:
        # Static only for extended charts (they go to whitepaper)
        create_storage_chart(lang, animated=False)
        create_latency_chart(lang, animated=False)
        create_pytorch_fps_chart(lang, animated=False)
        create_cold_start_chart(lang, animated=False)
        create_cloud_streaming_chart(lang, animated=False)
        create_random_access_penalty_chart(lang, animated=False)
        create_training_loss_chart(lang, animated=False)
        
    print("All extended charts generated.")
