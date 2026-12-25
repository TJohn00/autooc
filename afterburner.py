"""Save a tuned curve into an MSI Afterburner profile slot (always backs up first)."""
import glob
import os
import re
import shutil
import struct
import subprocess
import time

from nv import N_CORE

PROFILES = r"C:\Program Files (x86)\MSI Afterburner\Profiles"


def running():
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq MSIAfterburner.exe", "/NH"],
                         capture_output=True, text=True).stdout
    return "msiafterburner" in out.lower()


def close():
    """Ask Afterburner to exit, then insist. Needs admin, because Afterburner runs as admin."""
    for force in ([], ["/F"]):
        if not running():
            return True
        subprocess.run(["taskkill", *force, "/IM", "MSIAfterburner.exe"], capture_output=True)
        for _ in range(10):
            if not running():
                return True
            time.sleep(0.5)
    return not running()


def profile_file():
    files = glob.glob(os.path.join(PROFILES, "VEN_10DE*.cfg"))
    return files[0] if len(files) == 1 else None


def encode_curve(live, offsets):
    """Afterburner's blob: 12-byte header, then (mV, MHz without offset, offset) floats."""
    raw = struct.pack("<III", 0x00020000, N_CORE, 0)
    for (mv, mhz), off in zip(live, offsets):
        raw += struct.pack("<3f", mv, mhz - off, off)
    return raw.ljust(3224, b"\0").hex().upper()


def add_profile(text, slot, live, offsets, power_percent, overwrite=False, mem=0):
    m = re.search(rf"(?ms)^\[Profile{slot}\]\n.*?(?=^\[|\Z)", text)
    if m and re.search(r"(?m)^(VFCurve|PowerLimit|CoreClkBoost)=\S", m[0]) and not overwrite:
        raise ValueError(f"Afterburner slot {slot} is already in use.")
    body = (f"[Profile{slot}]\nFormat=2\nPowerLimit={power_percent}\nThermalLimit=\nThermalPrioritize=0\n"
            f"CoreClkBoost=0\nVFCurve={encode_curve(live, offsets)}\nMemClkBoost={round(mem * 1000)}\n"
            "FanMode=1\nFanSpeed=30\nFanMode2=\nFanSpeed2=\nCoreVoltageBoost=0\n")
    if m:
        return text[:m.start()] + body + text[m.end():]
    return text.rstrip("\n") + "\n" + body


def save(slot, live, offsets, power_percent, backup_dir, overwrite=False, mem=0):
    path = profile_file()
    if not path:
        raise ValueError("Could not find exactly one Afterburner profile for an NVIDIA GPU.")
    if running():
        raise ValueError("Close MSI Afterburner first, or it will overwrite the file.")
    with open(path, encoding="latin-1") as f:
        text = f.read()
    new = add_profile(text, slot, live, offsets, power_percent, overwrite, mem)
    os.makedirs(backup_dir, exist_ok=True)
    backup = os.path.join(backup_dir, time.strftime("%Y%m%d-%H%M%S-") + os.path.basename(path))
    shutil.copy2(path, backup)
    with open(path, "w", encoding="latin-1") as f:
        f.write(new)
    return backup
