"""Optional music playback controller supporting Yandex Music and YouTube (yt-dlp).

Downloads audio tracks into a bounded local cache (`MEDIA_CACHE_DIR`, default 500 MB)
and sends them to the running assistant's player via `bin/station-play` (Unix socket).
"""

import glob
import json
import os
import shutil
import subprocess
import threading
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE = os.path.join(REPO_ROOT, "data", "media-cache")
DEFAULT_PLAY_BIN = os.path.join(REPO_ROOT, "bin", "station-play")
CACHE_LIMIT_BYTES = 500 * 1024**2


def _play_bin() -> str:
    return os.environ.get("STATION_PLAY_BIN", DEFAULT_PLAY_BIN)


def _cache_dir() -> str:
    return os.environ.get("MEDIA_CACHE_DIR", DEFAULT_CACHE)


def _trim_cache(cache_dir: str, limit: int = CACHE_LIMIT_BYTES):
    files = sorted(glob.glob(os.path.join(cache_dir, "*")), key=os.path.getmtime)
    size = sum(os.path.getsize(f) for f in files if os.path.isfile(f))
    while len(files) > 1 and size > limit:
        f = files.pop(0)
        try:
            size -= os.path.getsize(f)
            os.unlink(f)
        except OSError:
            pass


def player_cmd(*args) -> dict:
    """Invoke `station-play` CLI and parse its JSON response."""
    r = subprocess.run([_play_bin(), *args], capture_output=True, text=True, timeout=10)
    lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
    if not lines:
        return {}
    try:
        return json.loads(lines[-1])
    except Exception:
        return {}


def _artists(track) -> str:
    try:
        return ", ".join(a.name for a in (track.artists or []))
    except Exception:
        return ""


class YandexMusicController:
    """Queue and radio controller backed by the unofficial `yandex-music` library."""

    def __init__(self, log=print, token_file: str | None = None, cache_dir: str | None = None):
        self.log = log
        self.token_file = token_file or os.environ.get("YANDEX_MUSIC_TOKEN_FILE", "").strip()
        self.cache_dir = cache_dir or _cache_dir()
        self.client = None
        self.lock = threading.Lock()
        self.queue = []
        self.station = None
        self.batch = None
        self.cur = None
        self.session = 0
        self.paused = False

    def enabled(self) -> bool:
        return bool(self.token_file and os.path.isfile(self.token_file))

    def _c(self):
        if self.client is None:
            from yandex_music import Client

            with open(self.token_file, encoding="utf-8") as f:
                tok = json.load(f)["access_token"]
            self.client = Client(tok).init()
        return self.client

    def wave(self) -> str:
        return self._start_station("user:onyourwave", [], "Моя волна")

    def search(self, query: str) -> str | None:
        c = self._c()
        r = c.search(query, type_="all")
        best = r.best
        if best is None:
            return None
        t, obj = best.type, best.result
        if t == "track":
            return self._start_station(f"track:{obj.id}", [obj], f"{_artists(obj)} — {obj.title}")
        if t == "artist":
            tracks = c.artists_tracks(obj.id, page_size=10).tracks or []
            return self._start_station(f"artist:{obj.id}", tracks[:3], obj.name)
        if t == "album":
            alb = c.albums_with_tracks(obj.id)
            tracks = [x for v in (alb.volumes or []) for x in v]
            return self._start_list(tracks, f"альбом «{obj.title}»")
        if t == "playlist":
            pl = obj.fetch_tracks() if hasattr(obj, "fetch_tracks") else []
            return self._start_list([x.track or x.fetch_track() for x in pl][:50], f"плейлист «{obj.title}»")
        return None

    def _start_station(self, station: str, first: list, title: str) -> str:
        c = self._c()
        try:
            res = c.rotor_station_tracks(station)
            self.batch = res.batch_id
            more = [x.track for x in res.sequence]
        except Exception as e:
            self.log("ym station error:", station, repr(e))
            more = []
            self.batch = None
        seen = {str(t.id) for t in first}
        with self.lock:
            self.station = station
            self.queue = list(first) + [t for t in more if str(t.id) not in seen]
        self._run()
        return title

    def _start_list(self, tracks: list, title: str) -> str:
        with self.lock:
            self.station = None
            self.queue = list(tracks)
        self._run()
        return title

    def _more(self):
        if not self.station:
            return
        try:
            res = self._c().rotor_station_tracks(self.station, queue=str(self.cur.id) if self.cur else None)
            self.batch = res.batch_id
            with self.lock:
                self.queue += [x.track for x in res.sequence]
        except Exception as e:
            self.log("ym more error:", repr(e))

    def _run(self):
        self.session += 1
        sid = self.session
        self.paused = False
        threading.Thread(target=self._loop, args=(sid,), daemon=True).start()

    def _download(self, track) -> str:
        os.makedirs(self.cache_dir, exist_ok=True)
        path = os.path.join(self.cache_dir, f"ym-{track.id}.mp3")
        if not os.path.isfile(path):
            track.download(path + ".part", codec="mp3", bitrate_in_kbps=192)
            os.replace(path + ".part", path)
        _trim_cache(self.cache_dir)
        return path

    def _loop(self, sid: int):
        while sid == self.session:
            with self.lock:
                track = self.queue.pop(0) if self.queue else None
            if track is None:
                self._more()
                with self.lock:
                    track = self.queue.pop(0) if self.queue else None
                if track is None:
                    self.log("ym: queue empty")
                    return
            try:
                path = self._download(track)
            except Exception as e:
                self.log("ym download error:", repr(e))
                continue
            if sid != self.session:
                return
            self.cur = track
            dur = (track.duration_ms or 0) / 1000.0
            player_cmd(path)
            t0 = time.time()
            self.log(f"ym play: {_artists(track)} — {track.title} ({dur:.0f}s)")
            if self.station and len(self.queue) < 2:
                threading.Thread(target=self._more, daemon=True).start()
            time.sleep(2)
            while sid == self.session:
                st = player_cmd("--status")
                if st.get("paused"):
                    t0 += 1
                if not st.get("playing") and not st.get("paused"):
                    break
                time.sleep(1)
            if sid != self.session:
                return
            if dur and time.time() - t0 < dur - 5:
                self.log("ym: stopped by user")
                self.session += 1
                return

    def next(self) -> bool:
        if self.cur is None and not self.queue:
            return False
        self.session += 1
        player_cmd("--stop")
        self._run()
        return True

    def stop(self):
        self.session += 1
        player_cmd("--stop")

    def pause(self):
        player_cmd("--pause")

    def resume(self):
        player_cmd("--resume")

    def like(self) -> str | None:
        if self.cur is None:
            return None
        try:
            self._c().users_likes_tracks_add(self.cur.id)
            return f"{_artists(self.cur)} — {self.cur.title}"
        except Exception as e:
            self.log("ym like error:", repr(e))
            return None

    def now(self) -> str | None:
        return f"{_artists(self.cur)} — {self.cur.title}" if self.cur else None


class YouTubePlayer:
    """Fallback music search & download using `yt-dlp`."""

    def __init__(self, log=print, cache_dir: str | None = None, proxy: str | None = None):
        self.log = log
        self.cache_dir = cache_dir or _cache_dir()
        self.proxy = proxy if proxy is not None else os.environ.get("MUSIC_PROXY", "").strip()
        self.ytdlp = os.environ.get("YTDLP_BIN", "").strip() or shutil.which("yt-dlp") or "yt-dlp"

    def play(self, query: str) -> str | None:
        os.makedirs(self.cache_dir, exist_ok=True)
        t0 = time.time()
        cmd = [self.ytdlp]
        if self.proxy:
            cmd += ["--proxy", self.proxy]
        cmd += [
            "-f",
            "bestaudio[ext=m4a]/bestaudio",
            "--no-playlist",
            "--max-filesize",
            "90M",
            "--match-filter",
            "duration < 3700 & !is_live",
            "--max-downloads",
            "1",
            "--no-warnings",
            "-o",
            os.path.join(self.cache_dir, "%(id)s.%(ext)s"),
            "--print",
            "title",
            "--print",
            "after_move:filepath",
            f"ytsearch10:{query}",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        lines = [l for l in r.stdout.splitlines() if l.strip()]
        if len(lines) < 2 or not os.path.isfile(lines[-1]):
            self.log("youtube: not found:", query, r.stderr[-200:])
            return None
        title, path = lines[0], lines[-1]
        player_cmd(path)
        self.log(f"youtube: {query!r} -> {title!r} ({time.time() - t0:.1f}s)")
        _trim_cache(self.cache_dir)
        return title

    @staticmethod
    def control(cmd: str):
        """`stop` | `pause` | `resume`."""
        player_cmd("--" + cmd)


class MusicController:
    """Unified music interface: prefers Yandex Music when configured, falls back to YouTube."""

    def __init__(self, log=print):
        self.log = log
        self.ym = YandexMusicController(log=log)
        self.yt = YouTubePlayer(log=log)

    def play(self, query: str) -> str | None:
        title = None
        if self.ym.enabled():
            try:
                title = self.ym.search(query)
            except Exception as e:
                self.log("ym search error:", repr(e))
            if title:
                self.log(f"ym: {query!r} -> {title!r}")
        if title is None:
            if self.ym.enabled():
                self.ym.stop()
            title = self.yt.play(query)
        return title

    def control(self, cmd: str) -> str | None:
        """Handle playback action: wave, next, like, stop, pause, resume."""
        if cmd == "wave" and self.ym.enabled():
            return self.ym.wave()
        if cmd == "next" and self.ym.enabled():
            self.ym.next()
            return None
        if cmd == "like" and self.ym.enabled():
            return self.ym.like()
        if cmd == "stop":
            if self.ym.enabled():
                self.ym.stop()
            self.yt.control("stop")
            return None
        if cmd in ("pause", "resume"):
            self.yt.control(cmd)
            return None
        return None
