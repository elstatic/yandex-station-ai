"""Optional Yandex Smart Home IoT API controller (`https://api.iot.yandex.net/v1.0`).

Reads `YANDEX_IOT_TOKEN` from environment or from `YANDEX_IOT_ENV_FILE`.
Supports voice actions such as turning devices on/off, setting brightness,
color, color temperature, and querying device state.
"""

import json
import os
import time
import urllib.request

API = "https://api.iot.yandex.net/v1.0"

COLORS = {
    "красн": 0,
    "red": 0,
    "оранж": 30,
    "orange": 30,
    "жёлт": 55,
    "желт": 55,
    "yellow": 55,
    "зелён": 120,
    "зелен": 120,
    "green": 120,
    "голуб": 190,
    "cyan": 180,
    "бирюз": 175,
    "син": 230,
    "blue": 230,
    "фиолет": 275,
    "purple": 275,
    "сирен": 290,
    "розов": 320,
    "pink": 320,
    "малин": 335,
}

TEMPS = {
    "тёпл": 2700,
    "тепл": 2700,
    "warm": 2700,
    "холодн": 6500,
    "cold": 6500,
    "cool": 6500,
    "дневн": 4500,
    "нейтральн": 4500,
    "бел": 4500,
    "white": 4500,
}


def _read_token(env_file: str | None = None) -> str:
    direct = os.environ.get("YANDEX_IOT_TOKEN", "").strip()
    if direct:
        return direct
    path = env_file or os.environ.get("YANDEX_IOT_ENV_FILE", "").strip()
    if not path or not os.path.isfile(path):
        return ""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("YANDEX_IOT_TOKEN="):
                    return line.split("=", 1)[1].strip().strip("'\"")
    except OSError:
        return ""
    return ""


class SmartHome:
    """Client for Yandex Smart Home REST API."""

    def __init__(self, log=print, token: str | None = None, env_file: str | None = None):
        self.log = log
        self._explicit_token = token
        self._env_file = env_file
        self.info = None
        self.at = 0.0

    def _token(self) -> str:
        return self._explicit_token or _read_token(self._env_file)

    def enabled(self) -> bool:
        return bool(self._token())

    def _req(self, path: str, body=None):
        token = self._token()
        if not token:
            raise RuntimeError("YANDEX_IOT_TOKEN is not configured")
        req = urllib.request.Request(
            API + path,
            json.dumps(body).encode() if body is not None else None,
            {"Authorization": "Bearer " + token, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.load(resp)

    def _load(self, fresh: bool = False):
        if fresh or self.info is None or time.time() - self.at > 300:
            self.info = self._req("/user/info")
            self.at = time.time()
        return self.info

    def _devices(self):
        d = self._load()
        rooms = {r["id"]: r["name"] for r in d.get("rooms", [])}
        devs = [
            x
            for x in d.get("devices", [])
            if x.get("type") != "devices.types.smart_speaker.yandex.station.micro"
            and not x.get("type", "").endswith(".micro")
        ]
        return devs, rooms

    def summary(self) -> str:
        """Short Russian summary of available smart-home devices for LLM prompt context."""
        try:
            devs, rooms = self._devices()
        except Exception as e:
            self.log("smart_home load error:", repr(e))
            return ""
        parts = []
        for x in devs:
            caps = {c["type"].split(".")[-1] for c in x.get("capabilities", [])}
            can = (
                ["вкл/выкл"]
                + (["яркость"] if "range" in caps else [])
                + (["цвет"] if "color_setting" in caps else [])
            )
            parts.append(f'{x["name"]} ({rooms.get(x.get("room"), "без комнаты")}: {", ".join(can)})')
        return "Устройства умного дома: " + "; ".join(parts) + "." if parts else ""

    def _find(self, name: str):
        devs, rooms = self._devices()
        n = name.lower().strip()
        for x in devs:
            if x["name"].lower() == n:
                return x
        for x in devs:
            if n in x["name"].lower() or x["name"].lower() in n:
                return x
        for x in devs:
            room_name = rooms.get(x.get("room"), "").lower()
            if room_name and room_name[:5] in n and x.get("type", "").endswith("light"):
                return x
        return None

    def act(self, name: str, action: str) -> str | None:
        """Execute a device action. Returns spoken status/error string, or None on silent success."""
        x = self._find(name)
        if x is None:
            return f"Не нашёл устройство «{name}»."
        a = action.lower().strip()
        if a.startswith("состоян") or a.startswith("статус") or a.startswith("status"):
            return self.state(x)

        acts = []
        for part in [p.strip() for p in a.replace(" и ", ",").split(",") if p.strip()]:
            if part.startswith("вкл") or part in ("on", "turn on"):
                acts.append(("on_off", "on", True))
            elif part.startswith("выкл") or part in ("off", "turn off"):
                acts.append(("on_off", "on", False))
            elif part.startswith("ярк") or part.startswith("bright") or part.endswith("%") or part.isdigit():
                digits = "".join(c for c in part if c.isdigit())
                v = int(digits) if digits else 50
                acts += [("on_off", "on", True), ("range", "brightness", max(1, min(100, v)))]
            else:
                matched = False
                for k, h in COLORS.items():
                    if k in part:
                        acts += [("on_off", "on", True), ("color_setting", "hsv", {"h": h, "s": 100, "v": 100})]
                        matched = True
                        break
                if not matched:
                    for k, t in TEMPS.items():
                        if k in part:
                            acts += [("on_off", "on", True), ("color_setting", "temperature_k", t)]
                            break

        seen = set()
        deduped = []
        for item in acts:
            key = (item[0], item[1])
            if key not in seen:
                seen.add(key)
                deduped.append(item)

        if not deduped:
            return f"Не понял, что сделать с «{x['name']}»: {action}."

        body = {
            "devices": [
                {
                    "id": x["id"],
                    "actions": [
                        {"type": f"devices.capabilities.{t}", "state": {"instance": i, "value": v}}
                        for t, i, v in deduped
                    ],
                }
            ]
        }
        r = self._req("/devices/actions", body)
        bad = [
            c
            for d in r.get("devices", [])
            for c in d.get("capabilities", [])
            if c.get("state", {}).get("action_result", {}).get("status") != "DONE"
        ]
        self.log("smart_home:", x["name"], action, "->", "ok" if not bad else bad)
        self.at = 0.0
        return None if not bad else f"{x['name']} не ответил на команду."

    def state(self, x: dict) -> str:
        d = self._req(f"/devices/{x['id']}")
        caps = {c["state"]["instance"]: c["state"]["value"] for c in d.get("capabilities", []) if c.get("state")}
        props = {p["state"]["instance"]: p["state"]["value"] for p in d.get("properties", []) if p.get("state")}
        s = f"{x['name']}: " + ("включён" if caps.get("on") else "выключен")
        if caps.get("on") and "brightness" in caps:
            s += f", яркость {caps['brightness']} процентов"
        if "power" in props:
            s += f", потребляет {round(props['power'])} ватт"
        return s + "."
