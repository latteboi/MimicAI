"""Installs MimicAI, or updates an install. Safe to run again: it never replaces an
encryption key, and asks before replacing the service file or restarting the bot.
"""
import difflib
import os
import subprocess
import sys
import venv
import platform
import shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
SERVICE_NAME = "mimicai.service"
SERVICE_PATH = f"/etc/systemd/system/{SERVICE_NAME}"
MEDIA_MANIFEST = os.path.join("native", "mimic_media", "Cargo.toml")

def data_dir():
    return os.getenv("MIMIC_DATA_DIR") or os.path.join("cogs", "data")

def has_data():
    """Whether there is anything a new key could not read. Hidden files do not count."""
    return any(not name.startswith(".") for _, _, names in os.walk(data_dir()) for name in names)

def ask(question):
    return input(f"{question} [y/N]: ").strip().lower() == "y"

def read_service():
    try:
        with open(SERVICE_PATH, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None

def service_folder():
    """The folder the installed service runs, or None."""
    for line in (read_service() or "").splitlines():
        if line.startswith("WorkingDirectory="):
            return line.split("=", 1)[1].strip()
    return None

def runs_this_folder():
    folder = service_folder()
    return folder is not None and os.path.realpath(folder) == os.path.realpath(ROOT)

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

def configure_env(venv_python):
    """Writes .env on a first install, and at no other time. The bot writes its own
    system_lock.json on first start, once the credentials are shown to work."""
    if os.path.exists(".env"):
        print(" - .env found: your token and encryption key are kept.")
        return
    if has_data():
        print(" ! There is saved data but no .env here. No key was made: a new one could not read it.")
        print("   If your key is in Google Secret Manager or environment variables, this is expected.")
        print("   Otherwise restore .env from a backup before starting the bot.")
        return

    def clean(value):
        return "".join(str(value or "").replace('"', "").replace("'", "").split())

    print(" - Generating secure encryption key...")
    gen_key_code = "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
    key = clean(subprocess.check_output([venv_python, "-c", gen_key_code]).decode())

    token = clean(input("Enter your Discord Bot Token (SDK): "))
    while not token:
        token = clean(input("The token cannot be blank. Enter it again: "))
    owner_id = clean(input("Enter your Discord User ID (Owner): "))
    while not owner_id.isdigit():
        owner_id = clean(input("That is not a numeric Discord User ID. Enter it again: "))

    # O_EXCL: never over a file that is there. 0600: it holds the token and the key.
    with os.fdopen(os.open(".env", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        f.write(f"PLACEHOLDER_EMOJI=⌛\nDISCORD_SDK={token}\nDISCORD_OWNER_ID={owner_id}\nENCRYPTION_KEY={key}\n")
    print("\nSUCCESS: .env created. Back it up somewhere safe: without its key, your saved data cannot be read.")

def unit_text(venv_python):
    import getpass
    # Rebuilds the media library after an update (about a second when nothing
    # changed). `-`: a failed build still starts the bot, without the library. A
    # cold build on a small VM can take minutes, and ExecStartPre counts against
    # the start timeout, which fails the start whatever the `-` says: hence 300 s.
    cargo = shutil.which("cargo")
    rebuild = (f"ExecStartPre=-{cargo} build --release --manifest-path "
               f"{os.path.join(ROOT, MEDIA_MANIFEST)}\nTimeoutStartSec=300\n") if cargo else ""
    return f"""[Unit]
Description=MimicAI Self-Hosted Bot
After=network.target

[Service]
Type=simple
User={getpass.getuser()}
WorkingDirectory={ROOT}
# glibc allocator tuning. BotManager applies the same settings via mallopt() at
# startup, but these apply from process start — before the interpreter has
# allocated anything — so they are strictly better where systemd is in play.
# MALLOC_MMAP_THRESHOLD_ pinned at 128 KB disables glibc's dynamic threshold
# growth, which otherwise strands a multi-megabyte image buffer in the heap for
# the life of the process. MALLOC_ARENA_MAX=2 suits a 0.25 vCPU baseline.
Environment=MALLOC_ARENA_MAX=2
Environment=MALLOC_MMAP_THRESHOLD_=131072
Environment=MALLOC_TRIM_THRESHOLD_=131072
{rebuild}ExecStart={os.path.abspath(venv_python)} BotManager.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
"""

def configure_service(venv_python):
    """Installs the service, or shows what a newer one would change and offers a restart."""
    current, wanted = read_service(), unit_text(venv_python)
    if current is None:
        if not ask("\nDo you want to install MimicAI as a system service? (Auto-start on boot)"):
            return
    elif current != wanted:
        print("\nThe service file differs from the standard one:")
        print("".join(difflib.unified_diff(current.splitlines(True), wanted.splitlines(True),
                                           "installed", "standard")))
        if not ask("Replace it? Lines marked - are lost"):
            wanted = current
    else:
        print(" - The service file is up to date.")

    try:
        if wanted != current:
            with open(SERVICE_NAME, "w", encoding="utf-8") as f:
                f.write(wanted)
            print("\n - Requesting permissions to install service...")
            for cmd in (["sudo", "mv", os.path.join(ROOT, SERVICE_NAME), SERVICE_PATH],
                        ["sudo", "chown", "root:root", SERVICE_PATH],
                        ["sudo", "systemctl", "daemon-reload"]):
                subprocess.check_call(cmd)
        if current is None:
            subprocess.check_call(["sudo", "systemctl", "enable", "--now", SERVICE_NAME])
            print(f"SUCCESS: MimicAI service is active and set to run on boot.")
        elif not runs_this_folder():
            print(f" ! The service runs {service_folder()}, not this folder, so it was not restarted.")
        elif ask("\nRestart MimicAI now to apply the update?"):
            subprocess.check_call(["sudo", "systemctl", "restart", SERVICE_NAME])
            print(" - Restarted.")
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"\n ! The service step failed: {e}")
        print(f"   Run it again, or finish by hand with: sudo systemctl daemon-reload && sudo systemctl restart {SERVICE_NAME}")

def setup_mimic():
    os.chdir(ROOT)  # every path below is relative to the bot's folder, wherever this is run from
    updating = os.path.exists(".env") or has_data()
    print("--- MimicAI Setup: updating this install ---" if updating else "--- MimicAI Self-Hosted Setup ---")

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
            print(" ! The media library did not build; GIFs will go to models as uploaded, and oversized pictures will fail.")
    else:
        print(" - Rust not found: skipping the optional media library (GIFs go to models as uploaded, oversized pictures fail).")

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
    configure_env(venv_python)

    # 5. Linux Service Configuration (systemd)
    if platform.system() == "Linux":
        configure_service(venv_python)

    activate_cmd = "source .venv/bin/activate" if platform.system() != "Windows" else ".venv\\Scripts\\activate"
    service_installed = platform.system() == "Linux" and runs_this_folder()
    
    print("\n" + "="*48)
    print("SETUP COMPLETE!")
    print("="*48)
    
    if service_installed:
        print("STATUS: MimicAI runs as a background service.")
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