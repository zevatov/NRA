#!/usr/bin/env python3
import os
import sys
import subprocess
import tempfile
import shutil

ENV_FILE = ".env.server"

def get_server_config():
    """Load config from .env.server or prompt user and save it."""
    config = {}
    if os.path.exists(ENV_FILE):
        print(f"⚙️ Reading server configuration from {ENV_FILE}...")
        with open(ENV_FILE, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    config[k.strip()] = v.strip()
                    
    # Validate or prompt
    fields = [
        ("SERVER_IP", "Enter server IP address (e.g. 159.223.10.45): "),
        ("SERVER_PORT", "Enter SSH port (default 22): "),
        ("SERVER_USER", "Enter SSH username (default root): "),
        ("SERVER_PASS", "Enter SSH password: ")
    ]
    
    updated = False
    for k, prompt in fields:
        if k not in config or not config[k]:
            val = input(prompt).strip()
            if not val:
                if k == "SERVER_PORT":
                    val = "22"
                elif k == "SERVER_USER":
                    val = "root"
                else:
                    print(f"❌ Error: {k} is required.")
                    sys.exit(1)
            config[k] = val
            updated = True
            
    if updated:
        with open(ENV_FILE, "w") as f:
            f.write("# NRA Remote Server Configuration\n")
            for k, v in config.items():
                f.write(f"{k}={v}\n")
        print(f"💾 Configuration saved to {ENV_FILE}")
        
    return config

def run_expect_script(script_content):
    """Create a temporary expect script, run it, and clean up."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".exp", delete=False) as f:
        f.write(script_content)
        temp_name = f.name
        
    os.chmod(temp_name, 0o755)
    try:
        # Run expect command
        result = subprocess.run(["expect", "-f", temp_name], check=True)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"❌ Script execution failed: {e}")
        return False
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)

def main():
    print("🚀 Starting NRA Remote Deployment & Testing Tool v6.7")
    config = get_server_config()
    
    ip = config["SERVER_IP"]
    port = config["SERVER_PORT"]
    user = config["SERVER_USER"]
    password = config["SERVER_PASS"]
    
    # 1. Archive local repository (excluding build directories/venv)
    print("\n📦 Step 1: Packing local source code...")
    archive_name = "nra_project.tar.gz"
    
    # Excludes list
    excludes = [
        "--exclude=target",
        "--exclude=.git",
        "--exclude=.venv",
        "--exclude=__pycache__",
        "--exclude=.pytest_cache",
        f"--exclude={archive_name}",
        "--exclude=*.nra"
    ]
    
    try:
        # Navigate to repository root
        cwd = os.path.dirname(os.path.abspath(__file__))
        cmd = ["tar"] + excludes + ["-czf", archive_name, "."]
        subprocess.run(cmd, cwd=cwd, check=True)
        archive_path = os.path.join(cwd, archive_name)
        print(f"✅ Created archive: {archive_path} ({os.path.getsize(archive_path) / (1024*1024):.2f} MB)")
    except Exception as e:
        print(f"❌ Failed to pack source code: {e}")
        sys.exit(1)
        
    # 2. SCP archive to remote server
    print(f"\n📡 Step 2: Uploading archive to {user}@{ip}:{port}...")
    scp_script = f"""#!/usr/bin/expect -f
set timeout 300
spawn scp -P {port} -o StrictHostKeyChecking=no {archive_name} {user}@{ip}:~/
expect {{
    "password:" {{
        send "{password}\\r"
        exp_continue
    }}
    "100%" {{
        exp_continue
    }}
    eof
}}
"""
    if not run_expect_script(scp_script):
        print("❌ Upload failed.")
        sys.exit(1)
    print("✅ Archive uploaded successfully.")
    
    # Remove local temp archive
    if os.path.exists(archive_path):
        os.remove(archive_path)
        
    # 3. SSH execution: Unpack, Install deps via uv, Compile & Test
    print("\n⚡ Step 3: Running remote setup, compilation, and tests...")
    
    # Combined shell command to execute on server
    remote_commands = (
        "mkdir -p ~/nra && "
        f"tar -xzf ~/{archive_name} -C ~/nra && "
        f"rm -f ~/{archive_name} && "
        "cd ~/nra && "
        # 1. Install Rust if missing
        "if ! command -v cargo &> /dev/null; then "
        "  echo '🦀 Installing Rust...'; "
        "  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y; "
        "  source $HOME/.cargo/env; "
        "else "
        "  source $HOME/.cargo/env || true; "
        "fi && "
        # 2. Install pip/uv if missing
        "echo '🐍 Installing python dependencies...' && "
        # 3. Detect GPU and CUDA version to install compatible PyTorch dynamically
        "CUDA_VER=$(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9]*\\.[0-9]*' | cut -d: -f2 | xargs || nvcc --version 2>/dev/null | grep -o 'release [0-9]*\\.[0-9]*' | cut -d' ' -f2 || echo '') && "
        "if [ ! -z \"$CUDA_VER\" ]; then "
        "  echo \"📊 Detected Remote CUDA Version: $CUDA_VER\"; "
        "  MAJOR_VER=$(echo $CUDA_VER | cut -d. -f1); "
        "  MINOR_VER=$(echo $CUDA_VER | cut -d. -f2); "
        "  uv pip install maturin pytest datasets zstandard --system; "
        "  if [ \"$MAJOR_VER\" -gt 12 ] || ( [ \"$MAJOR_VER\" -eq 12 ] && [ \"$MINOR_VER\" -ge 4 ] ); then "
        "    echo \"🚀 Installing PyTorch with CUDA 12.4/12.6+ compatibility (Optimized for Blackwell/sm_120)... \"; "
        "    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --system --upgrade; "
        "  elif [ \"$MAJOR_VER\" -eq 12 ]; then "
        "    echo \"🚀 Installing PyTorch with CUDA 12.1 compatibility... \"; "
        "    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 --system --upgrade; "
        "  else "
        "    echo \"🚀 Installing PyTorch with CUDA 11.8 compatibility... \"; "
        "    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118 --system --upgrade; "
        "  fi; "
        "else "
        "  echo \"🖥 No NVIDIA GPU / CUDA detected. Installing CPU-only PyTorch...\"; "
        "  uv pip install maturin pytest datasets zstandard --system && "
        "  uv pip install torch torchvision --system --upgrade; "
        "fi && "
        # 4. Build NRA Rust/Python bindings in release mode
        "echo '🛠 Compiling NRA project on server...' && "
        "cd ~/nra/nra-python && maturin develop --release && "
        # 5. Run test suite
        "echo '🧪 Running test suite on server...' && "
        "python3 -m pytest"
    )
    
    ssh_script = f"""#!/usr/bin/expect -f
set timeout 1200
spawn ssh -p {port} -o StrictHostKeyChecking=no {user}@{ip} {{ {remote_commands} }}
expect {{
    "password:" {{
        send "{password}\\r"
        exp_continue
    }}
    eof
}}
"""
    if not run_expect_script(ssh_script):
        print("❌ Remote execution failed.")
        sys.exit(1)
        
    print("\n🎉 All remote deployment steps completed successfully!")

if __name__ == "__main__":
    main()
