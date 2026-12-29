"""Append-only progress logger for ECHO v6.3."""
from __future__ import annotations
import os, time
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; RES=ROOT/"results"/"echo_v63"; START=RES/"START_EPOCH.txt"
def _start():
    RES.mkdir(parents=True,exist_ok=True)
    if not START.exists(): START.write_text(f"{time.time():.6f}",encoding="utf-8")
    return float(START.read_text().strip())
def log(msg,tag="v63",elapsed_min=None):
    RES.mkdir(parents=True,exist_ok=True); ep=_start(); now=time.time(); mins=(now-ep)/60.0 if elapsed_min is None else elapsed_min
    ts=datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S")
    try:
        import psutil; rss=int(psutil.Process(os.getpid()).memory_info().rss/1024/1024)
    except Exception: rss=0
    line=f"- {ts} | elapsed={mins:.1f} min | rss={rss} MB | {tag} | {msg}\n"
    with open(RES/"PROGRESS_LOG.md","a",encoding="utf-8") as f: f.write(line)
    print(line.rstrip(),flush=True)
