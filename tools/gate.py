"""Run one heavy command at a time once no game is running and 6 GB of RAM is free; input the command after --.
重い計算の関門。ゲーム（nightreign）が無く空きメモリ 6GB 以上になるまで待ち、
ロックを取って 1 本ずつコマンドを実行する。

使い方: python tools/gate.py [--min-free GB] -- python motor/train.py --args
出どころ: 運用の決まり（11-10）「重い計算は1本ずつ順番に回し、学習・最適化の前に必ず
Get-Process nightreign と空きメモリ（6GB 以上）を見て、ゲーム中なら待つ」。
--min-free: 軽い処理（使うメモリが 1〜2GB と分かっているもの）は閾値を下げてよい
（HANDOFF 11-10「gate.py 自体を作り替えるのは自由」。ゲーム中は閾値に関係なく待つ）。
"""
import os
import subprocess
import sys
import time
from pathlib import Path

LOCK = Path(__file__).resolve().parent.parent / ".compute.lock"
MIN_FREE_GB = 6.0


def game_running() -> bool:
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq nightreign.exe", "/NH"],
                         capture_output=True, text=True).stdout
    return "nightreign" in out.lower()


def free_gb() -> float:
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30


def lock_alive() -> bool:
    if not LOCK.exists():
        return False
    try:
        pid = int(LOCK.read_text().split()[0])
    except Exception:
        return False
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def main():
    if "--" not in sys.argv:
        print(__doc__)
        sys.exit(2)
    sep = sys.argv.index("--")
    cmd = sys.argv[sep + 1:]
    min_free = MIN_FREE_GB
    if "--min-free" in sys.argv[:sep]:
        min_free = float(sys.argv[sys.argv.index("--min-free") + 1])
    last = ""
    while True:
        reason = ""
        if game_running():
            reason = "a game (nightreign) is running"
        elif free_gb() < min_free:
            reason = f"free memory {free_gb():.1f} GB < {min_free} GB"
        elif lock_alive():
            reason = f"another heavy job is running ({LOCK.read_text().strip()})"
        if not reason:
            try:
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {' '.join(cmd)[:200]}".encode())
                os.close(fd)
                break
            except FileExistsError:
                if not lock_alive():
                    LOCK.unlink(missing_ok=True)
                continue
        if reason != last:
            print(f"[gate] waiting: {reason}", flush=True)
            last = reason
        time.sleep(60)
    print(f"[gate] running: {' '.join(cmd)} (free {free_gb():.1f} GB)", flush=True)
    try:
        # BuildArena の走行（〜11/14 03:00 JST）に CPU を空ける: 優先度 BelowNormal・4 コアまで
        # （11-11 22:30）。子プロセスにも引き継がれる。
        p = subprocess.Popen(cmd, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        try:
            import ctypes
            h = ctypes.windll.kernel32.OpenProcess(0x0200 | 0x0400, False, p.pid)
            ctypes.windll.kernel32.SetProcessAffinityMask(h, 0xF000)
            ctypes.windll.kernel32.CloseHandle(h)
        except Exception as e:
            print("[gate] could not set CPU affinity:", e, flush=True)
        rc = p.wait()
    finally:
        LOCK.unlink(missing_ok=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
