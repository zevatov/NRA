import os
import json
import matplotlib.pyplot as plt
import numpy as np

def main():
    print("🧬 Starting Benchmark Chart Renderer...")
    
    docs_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "docs", "assets"))
    pytorch_json_path = os.path.join(docs_dir, "benchmark_pytorch_results.json")
    gpu_json_path = os.path.join(docs_dir, "benchmark_gpu_results.json")
    output_chart_path = os.path.join(docs_dir, "benchmark_charts.png")
    
    if not os.path.exists(pytorch_json_path) or not os.path.exists(gpu_json_path):
        print("Error: JSON results files not found. Please run benchmark_pytorch_full.py and benchmark_gpu_training.py first.")
        return
        
    with open(pytorch_json_path, "r") as f:
        pytorch_data = json.load(f)
        
    with open(gpu_json_path, "r") as f:
        gpu_data = json.load(f)
        
    # Set modern dark-ish styling
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 6))
    
    # 1. Plot PyTorch Throughput (DataLoader num_workers comparison)
    workers = sorted([int(w) for w in pytorch_data["nra_map_tensors"].keys()])
    nra_map_tp = [pytorch_data["nra_map_tensors"][str(w)]["throughput_fps"] for w in workers]
    nra_iter_tp = [pytorch_data["nra_iterable_tensors"][str(w)]["throughput_fps"] for w in workers]
    wds_tp = [pytorch_data["webdataset_tensors"][str(w)]["throughput_fps"] for w in workers]
    arrow_tp = [pytorch_data["arrow_tensors"][str(w)]["throughput_fps"] for w in workers]
    
    x = np.arange(len(workers))
    width = 0.2
    
    ax1.bar(x - 1.5 * width, nra_map_tp, width, label='🏆 NRA Map', color='#4CAF50')
    ax1.bar(x - 0.5 * width, nra_iter_tp, width, label='⚡ NRA Iterable', color='#8BC34A')
    ax1.bar(x + 0.5 * width, wds_tp, width, label='WebDataset', color='#2196F3')
    ax1.bar(x + 1.5 * width, arrow_tp, width, label='HF Arrow', color='#FFC107')
    
    ax1.set_xlabel('DataLoader Workers (num_workers)', fontsize=12)
    ax1.set_ylabel('Throughput (files/second)', fontsize=12)
    ax1.set_title('PyTorch DataLoader Throughput (Higher is Better)', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{w} Workers" for w in workers])
    ax1.legend(frameon=True, facecolor='white', edgecolor='none')
    
    # Helper to plot GPU Training Performance (Subplots 2 and 3)
    formats = ['nra', 'webdataset', 'arrow']
    format_labels = ['🏆 NRA', 'WebDataset', 'HF Arrow']
    
    def plot_gpu_efficiency(ax, mode_key, title):
        mode_data = gpu_data[mode_key]
        gpu_util = [mode_data[f]["gpu_utilization_ratio"] * 100 for f in formats]
        io_wait = [mode_data[f]["avg_io_wait_ms"] for f in formats]
        throughput = [mode_data[f]["throughput_fps"] for f in formats]
        
        x_gpu = np.arange(len(formats))
        bars = ax.bar(x_gpu, throughput, width=0.4, color=['#4CAF50', '#2196F3', '#FFC107'], alpha=0.85)
        ax.set_ylabel('Throughput (images/second)', color='black', fontsize=12)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xticks(x_gpu)
        ax.set_xticklabels(format_labels)
        
        # Add throughput values on top of bars
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f} img/s',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
                        
        # Twin axis for IO Wait Time
        ax_twin = ax.twinx()
        ax_twin.plot(x_gpu, io_wait, color='#F44336', marker='o', linewidth=2.5, label='Avg IO Wait (ms)')
        ax_twin.set_ylabel('Average IO Wait (ms)', color='#F44336', fontsize=11)
        ax_twin.tick_params(axis='y', labelcolor='#F44336')
        ax_twin.set_ylim(0, max(io_wait) * 1.3 if max(io_wait) > 0 else 100)
        ax_twin.grid(False)
        if mode_key == "sequential":
            ax_twin.legend(loc='upper right', frameon=True, facecolor='white')
            
    # 2. Sequential Training Performance
    plot_gpu_efficiency(ax2, "sequential", "GPU Training: Sequential Access (No Shuffle)")
    
    # 3. Random Shuffled Training Performance
    plot_gpu_efficiency(ax3, "random", "GPU Training: Random Access (Shuffled)")
    
    plt.tight_layout()
    plt.savefig(output_chart_path, dpi=150)
    plt.close()
    
    print(f"🎉 Charts successfully rendered and saved to {output_chart_path}")

if __name__ == "__main__":
    main()
