"""Uninstalls MimicAI. By default it removes only what setup.py can rebuild; your data and
encryption key go only if you type DELETE, after an offered backup.
"""
import os
import platform
import shutil
import subprocess
import tarfile
import time

import setup as install

LOCK = os.path.join("cogs", "gemini_agent.lock")
#: What setup.py or the bot makes again.
SOFTWARE = [".venv", os.path.join("native", "mimic_media", "target"), install.SERVICE_NAME, LOCK]
#: The data before the key that reads it.
DATA = [os.path.join("cogs", "data"), ".env"]


def bot_running():
    """Whether a bot is using this folder: its lock file is refreshed every 30 seconds."""
    try:
        with open(LOCK) as f:
            stamp, pid = f.read().split()[:2]
        if time.time() - float(stamp) > 60:
            return False
        if platform.system() != "Windows":  # there, os.kill(pid, 0) is not a harmless probe
            os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, ValueError):
        return False
    return True


def back_up(paths):
    """One archive beside the bot's folder, readable by its owner alone."""
    target = os.path.join(os.path.dirname(install.ROOT), f"mimicai-backup-{time.strftime('%Y%m%d-%H%M%S')}.tar.gz")
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f, tarfile.open(fileobj=f, mode="w:gz", dereference=True) as tar:
            for path in paths:
                tar.add(path)
    except BaseException:
        os.remove(target)
        raise
    return target


def delete(path, failed):
    try:
        if os.path.islink(path):
            os.remove(path)
            failed.append(f"{path} was a link: what it pointed to is still there")
        elif os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)
    except OSError as e:
        failed.append(f"{path}: {e}")


def systemctl(*args):
    return subprocess.run(["sudo", "systemctl", *args]).returncode == 0


def remove_mimic():
    print("--- MimicAI Uninstall Utility ---")
    os.chdir(install.ROOT)  # never the folder it happens to be run from
    ours = platform.system() == "Linux" and install.runs_this_folder()
    software = [p for p in SOFTWARE if os.path.lexists(p)]
    data = [p for p in DATA if os.path.lexists(p)]

    if platform.system() == "Linux" and not ours and install.service_folder():
        print(f"The {install.SERVICE_NAME} service runs {install.service_folder()}, so it is left alone.")
    if not (ours or software or data):
        print(f"Nothing to remove in {install.ROOT}.")
        return 0

    print(f"\nWill remove from {install.ROOT}:")
    for item in ([f"the {install.SERVICE_NAME} service"] if ours else []) + software:
        print(f"  {item}")
    if input("Proceed? Your data and .env are not touched by this step. [y/N]: ").strip().lower() != "y":
        print("Aborted.")
        return 0

    delete_data = backup = False
    if data:
        print(f"\nYour data and encryption key: {', '.join(data)}")
        delete_data = input("Type DELETE to remove them too, or press Enter to keep them: ").strip() == "DELETE"
        if delete_data:
            backup = input("Save a backup beside this folder first? [Y/n]: ").strip().lower() != "n"

    # Stopped before anything goes, so nothing is written while it is copied or deleted.
    if ours and not systemctl("stop", install.SERVICE_NAME):
        print("\nThe service would not stop. Nothing was removed.")
        return 1
    stopped = f" The service is stopped: sudo systemctl start {install.SERVICE_NAME}" if ours else ""
    if bot_running():
        print("\nMimicAI is still running from this folder. Stop it and run this again. Nothing was removed." + stopped)
        return 1
    if backup:
        try:
            target = back_up(data)
        except (OSError, tarfile.TarError) as e:
            print(f"\nThe backup failed ({e}). Nothing was removed." + stopped)
            return 1
        print(f"\nBackup: {target}\nIt holds your data and key together, so keep it private.")
        if ".env" not in data:
            print("There is no .env here, so the backup has no key. Keep yours wherever it lives.")

    failed = []
    if ours:
        if not (systemctl("disable", install.SERVICE_NAME)
                and subprocess.run(["sudo", "rm", install.SERVICE_PATH]).returncode == 0
                and systemctl("daemon-reload")):
            failed.append(f"the {install.SERVICE_NAME} service was stopped but not fully removed")
    for path in software:
        delete(path, failed)
    if delete_data:
        for path in data:
            # A key is kept while anything it reads is left.
            if path == ".env" and any(os.path.lexists(p) for p in data if p != ".env"):
                failed.append(".env was kept, because some data could not be deleted")
                continue
            delete(path, failed)

    if failed:
        print("\nFinished with problems:")
        for line in failed:
            print(f"  {line}")
        return 1
    print("\nUNINSTALL COMPLETE")
    if data and not delete_data:
        print(f"Your data and .env are still in {install.ROOT}. Run setup.py to install again.")
    return 0


if __name__ == "__main__":
    raise SystemExit(remove_mimic())
