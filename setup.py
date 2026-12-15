import os
import subprocess
import sys
import venv
import platform
import shutil

MEDIA_MANIFEST = os.path.join("native", "mimic_media", "Cargo.toml")

def get_venv_python():
    """Returns the path to the python executable within the venv based on OS."""
    if platform.system() == "Windows":
        return os.path.join(".venv", "Scripts", "python.exe")
    return os.path.join(".venv", "bin", "python")

def run_pip(python_exe, command):
    """Runs pip using the specified python executable."""
    try:
        subprocess.check_call([python_exe, "-m", "pip", "install"] + command)
    except subprocess.CalledProcessError as e:
        print(f"Error installing dependencies: {e}")
        sys.exit(1)

def setup_mimic():
    print("--- MimicAI Self-Hosted Setup ---")

    # 0. Linux-specific preparation
    if platform.system() == "Linux":
        print("\n[1/5] Checking Linux system dependencies...")
        
        if subprocess.run(["which", "gcc"], capture_output=True).returncode != 0:
            print(" ! Warning: GCC compiler not found. Some libraries may fail to install.")
            print(" ! Recommendation: sudo apt install build-essential -y")

    # 1. Create Virtual Environment
    venv_dir = ".venv"
    activate_script = os.path.join(venv_dir, "Scripts", "activate") if platform.system() == "Windows" else os.path.join(venv_dir, "bin", "activate")
    
    if os.path.exists(venv_dir) and not os.path.exists(activate_script):
        print(f"\n[2/5] Found broken virtual environment folder. Deleting and recreating...")
        try:
            shutil.rmtree(venv_dir, ignore_errors=True)
        except Exception as e:
            print(f" ! Error cleaning up broken environment: {e}")
            sys.exit(1)

    if not os.path.exists(venv_dir):
        print("\n[2/5] Creating local virtual environment (.venv)...")
        venv.create(venv_dir, with_pip=True)
        print(" - Virtual environment created.")
    else:
        print("\n[2/5] Virtual environment already exists. Skipping creation.")

    venv_python = get_venv_python()

    try:
        subprocess.check_call([venv_python, "-m", "pip", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        print(" - Pip is missing inside the virtual environment. Attempting to repair...")
        try:
            subprocess.check_call([venv_python, "-m", "ensurepip", "--upgrade"])
            print(" - Pip restored successfully.")
        except subprocess.CalledProcessError:
            print(" ! Critical Error: Failed to install pip automatically.")
            print(" ! Please delete the .venv folder and run: sudo apt install python3-pip python3-venv -y")
            sys.exit(1)

    # 2. Install Dependencies inside Venv
    print("\n[3/5] Installing required libraries into the environment...")
    # NOTE: no Google SDK. Migration 2 replaced google-genai with a hand-rolled REST
    # adapter over httpx (see cogs/services/api_service.py), which removed 70 MB of
    # import baseline plus the websockets/requests/pydantic the SDK pulled in for Live
    # API and Vertex paths this bot never touched. aiohttp is not listed either -- no
    # module imports it directly any more; discord.py pulls it in transitively.
    #
    # This list is only a fallback for a checkout missing requirements.txt. That file
    # is the source of truth, so any change here has to be mirrored there.
    deps = ["discord.py", "orjson", "cryptography", "zstandard", "httpx", "curl_cffi", "numpy", "python-dotenv", "tzdata"]
    if sys.platform != "win32":
        deps.append("uvloop>=0.18")
    
    if os.path.exists("requirements.txt"):
        run_pip(venv_python, ["-r", "requirements.txt"])
    else:
        run_pip(venv_python, deps)

    # Optional: the native media library that shows characters an animated GIF's or WebP's
    # frames. Without Rust the bot runs the same, sending each GIF as it was uploaded.
    cargo = shutil.which("cargo")
    if cargo:
        print(" - Building the native media library (native/mimic_media)...")
        if subprocess.run([cargo, "build", "--release", "--manifest-path", MEDIA_MANIFEST]).returncode:
            print(" ! The media library did not build; GIFs will go to models as uploaded.")
    else:
        print(" - Rust not found: skipping the optional media library (GIFs go to models as uploaded).")

    # 3. Create Directory Structure
    print("\n[4/5] Creating data directories...")
    directories = [
        "cogs/data/users",
        "cogs/data/servers",
        "cogs/data/public_profiles",
        "cogs/data/models",
        "cogs/data/mod/docs",
        "cogs/data/sessions/global_chat"
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f" - Created: {directory}")

    # 4. Handle Environment Variables
    print("\n[5/5] Configuring environment...")
    
    def _clean_key(val):
        if not val: return ""
        import re
        return re.sub(r'\s+', '', str(val).replace('"', '').replace("'", ""))

    if not os.path.exists(".env"):
        print(" - Generating secure encryption key...")
        gen_key_code = "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
        fernet_key = _clean_key(subprocess.check_output([venv_python, "-c", gen_key_code]).decode())
        
        sdk_token = _clean_key(input("Enter your Discord Bot Token (SDK): "))
        owner_id = _clean_key(input("Enter your Discord User ID (Owner): "))
        while not owner_id.isdigit():  # the lock below records it: a blank one fails every later start
            owner_id = _clean_key(input("That is not a numeric Discord User ID. Enter it again: "))
        
        import hashlib
        import json
        lock_data = {
            "sdk_hash": hashlib.sha256(sdk_token.encode()).hexdigest(),
            "owner_hash": hashlib.sha256(owner_id.encode()).hexdigest(),
            "key_hash": hashlib.sha256(fernet_key.encode()).hexdigest()
        }
        os.makedirs("cogs/data", exist_ok=True)
        with open("cogs/data/system_lock.json", "w") as f:
            json.dump(lock_data, f)
        
        env_content = (
            f"PLACEHOLDER_EMOJI=⌛\n"
            f"DISCORD_SDK={sdk_token}\n"
            f"DISCORD_OWNER_ID={owner_id}\n"
            f"ENCRYPTION_KEY={fernet_key}\n"
        )

        with open(".env", "w", encoding="utf-8") as f:
            f.write(env_content)
        print("\nSUCCESS: .env file and system lock created.")
    else:
        print("\nINFO: .env file already exists. Configuration skipped to protect existing keys.")

    # 5. Linux Service Configuration (systemd)
    if platform.system() == "Linux":
        choice = input("\nDo you want to install MimicAI as a system service? (Auto-start on boot) [y/N]: ").strip().lower()
        if choice == 'y':
            import getpass
            username = getpass.getuser()
            current_dir = os.getcwd()
            venv_python_abs = os.path.abspath(venv_python)
            service_name = "mimicai.service"
            # Rebuilds the media library after an update (about a second when nothing
            # changed). `-`: a failed build still starts the bot, without the library. A
            # cold build on a small VM can take minutes, and ExecStartPre counts against
            # the start timeout, which fails the start whatever the `-` says: hence 300 s.
            cargo = shutil.which("cargo")
            rebuild = (f"ExecStartPre=-{cargo} build --release --manifest-path "
                       f"{os.path.join(current_dir, MEDIA_MANIFEST)}\nTimeoutStartSec=300\n") if cargo else ""
            service_path = f"/etc/systemd/system/{service_name}"
            
            service_content = f"""[Unit]
Description=MimicAI Self-Hosted Bot
After=network.target

[Service]
Type=simple
User={username}
WorkingDirectory={current_dir}
# glibc allocator tuning. BotManager applies the same settings via mallopt() at
# startup, but these apply from process start — before the interpreter has
# allocated anything — so they are strictly better where systemd is in play.
# MALLOC_MMAP_THRESHOLD_ pinned at 128 KB disables glibc's dynamic threshold
# growth, which otherwise strands a multi-megabyte image buffer in the heap for
# the life of the process. MALLOC_ARENA_MAX=2 suits a 0.25 vCPU baseline.
Environment=MALLOC_ARENA_MAX=2
Environment=MALLOC_MMAP_THRESHOLD_=131072
Environment=MALLOC_TRIM_THRESHOLD_=131072
{rebuild}ExecStart={venv_python_abs} BotManager.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
"""
            try:
                with open(service_name, "w") as f:
                    f.write(service_content)
                
                print("\n - Requesting permissions to install service...")
                cmds = [
                    ["sudo", "mv", os.path.join(current_dir, service_name), service_path],
                    ["sudo", "chown", "root:root", service_path],
                    ["sudo", "systemctl", "daemon-reload"],
                    ["sudo", "systemctl", "enable", service_name],
                    ["sudo", "systemctl", "start", service_name]
                ]
                
                for cmd in cmds:
                    subprocess.check_call(cmd)
                
                print(f"SUCCESS: MimicAI service is active and set to run on boot.")
                print(f" - View logs: journalctl -u {service_name} -f")
            except subprocess.CalledProcessError:
                print(f"\n ! Automation failed (likely password rejected). Please run manually:")
                print(f"   sudo mv {current_dir}/{service_name} /etc/systemd/system/")
                print(f"   sudo systemctl daemon-reload && sudo systemctl enable {service_name} --now")
            except Exception as e:
                print(f" ! Error installing service: {e}")

    activate_cmd = "source .venv/bin/activate" if platform.system() != "Windows" else ".venv\\Scripts\\activate"
    service_installed = (platform.system() == "Linux" and os.path.exists("/etc/systemd/system/mimicai.service"))
    
    print("\n" + "="*48)
    print("SETUP COMPLETE!")
    print("="*48)
    
    if service_installed:
        print("STATUS: MimicAI is now running in the background.")
        print(" - View logs:  journalctl -u mimicai -f")
        print(" - Stop bot:   sudo systemctl stop mimicai")
        print(" - Start bot:  sudo systemctl start mimicai")
    else:
        print(f"To run your bot, you MUST use the virtual environment:")
        if platform.system() == "Windows":
            print(f"\n1. Activate:    {activate_cmd}")
            print(f"2. Start Bot:   .venv\\Scripts\\python.exe BotManager.py")
        else:
            print(f"\n1. Activate:    {activate_cmd}")
            print(f"2. Start Bot:   python3 BotManager.py")
    
    print("\nNOTE: To uninstall, run 'python3 remove.py'")
    print("="*48)

if __name__ == "__main__":
    setup_mimic()