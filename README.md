# Yandex Station AI

Открытый голосовой ИИ-ассистент для рутованной **Яндекс Станции Лайт** (и совместимых Linux-колонок или обычного ПК с микрофоном).

Полностью заменяет штатную Алису на ваш собственный стек (**Vosk + Deepgram + LLM + Fish Audio**), сохраняя аппаратные возможности колонки — 4 PDM-микрофона с аппаратным loopback-каналом, LED-кольцо, физическую кнопку отключения микрофона и сенсорные кнопки управления — и позволяя в одну команду переключиться обратно на Алису.

## Возможности

- **Полная замена Алисы с мгновенным откатом** — переключение между кастомным ИИ-ассистентом и штатной Алисой одной командой `voice-mode custom | alice`.
- **Качественное эхоподавление (AEC)** — встроенный блочный адаптивный фильтр **PBFDAF** (`src/fdaf.py`) работает по синхронному 6-канальному потоку колонки (`plug:multi_capture`: 4 микрофона + опорный сигнал динамика) и даёт **−21 дБ** подавления эха (против −8 дБ у WebRTC APM). Можно перебивать ассистента голосом прямо во время его ответа.
- **Офлайн-споттер слова-активатора (Vosk)** — облачный STT (Deepgram) не получает аудио, пока вы не назовёте настроенное слово-активатор (`WAKE_WORDS`) или не нажмёте верхнюю кнопку колонки.
- **Двухуровневый «мозг» (Talker + Doer)** — быстрая потоковая API-модель (Groq / Anthropic / OpenAI-совместимые серверы) отвечает за доли секунды и выполняет команды, а сложные поручения (`[[TASK: ...]]`) передаёт фоновому CLI-агенту (Claude Code, Codex или произвольной команде) с голосовым отчётом по завершении.
- **Шёпот, как у Алисы** — детектор тональности (`tonal_fraction`) распознаёт шёпот, снижает громкость ответа и просит LLM и Fish Audio отвечать тихо и коротко.
- **Параллельный потоковый TTS (Fish Audio HTTP)** — предложения синтезируются параллельно без задержек на стыках, а `SeamFixer` (`src/seam.py`) убирает характерные щелчки Fish на 131072-м сэмпле фразы.
- **Кольцо и кнопки колонки** — анимации `listening` / `thinking` / `speaking` / `mute` / `level` через `/sys/class/leds` (`station/station-led`) и обработка кнопок громкости, микрофона и вызова ассистента.
- **Опциональные модули**:
  - Музыка через **Яндекс Музыку** («Моя волна», поиск, лайк, дальше) и запасной поиск на **YouTube** (`yt-dlp`).
  - Управление **Умным домом Яндекса** через официальный IoT API (`api.iot.yandex.net`).
  - **Распознавание голоса владельца** (`src/speaker/`, модель CAM++ через `sherpa-onnx` на CPU) для защиты от срабатываний на ТВ или чужие голоса.

## Архитектура

```mermaid
flowchart LR
    subgraph Station["Яндекс Станция Лайт (root, SSH)"]
        MIC["arecord plug:multi_capture<br/>6 ch @ 16 kHz (4 mic + loopback)"]
        SPK["aplay default<br/>mono @ 44.1 kHz"]
        HW["LED-кольцо (station-led)<br/>+ кнопки (/dev/input/event0..1)"]
    end

    subgraph Server["Linux-сервер / мини-ПК (Python + Pipecat)"]
        AEC["FDAF AEC (src/fdaf.py)<br/>−21 dB эхоподавление"]
        WAKE["WakeGate (Vosk offline)<br/>+ AGC (src/denoise.py)"]
        STT["Deepgram STT<br/>(nova-3, streaming)"]
        ECHO["EchoFilter<br/>+ голосовые команды<br/>+ Speaker ID (опц.)"]
        BRAIN["TalkerBrain / FastBrain<br/>(Groq / Anthropic / OpenAI)"]
        DOER["Фоновый агент (опц.)<br/>Claude / Codex / CLI"]
        TTS["FishHttpTTS + SeamFixer<br/>(параллельный HTTP)"]
        PLAYER["Player (PyAV)<br/>Яндекс Музыка / YouTube"]
    end

    MIC -- "SSH raw PCM" --> AEC --> WAKE --> STT --> ECHO --> BRAIN
    BRAIN -. "[[TASK: ...]]" .-> DOER -. "Голосовой отчёт" .-> TTS
    BRAIN --> TTS --> SPK
    BRAIN -. "[[MUSIC / HOME / VOLUME]]" .-> PLAYER --> SPK
    WAKE <--> HW
```

```text
[Станция: 6ch 16kHz] --SSH--> [FDAF AEC] --> [Vosk WakeGate] --> [Deepgram STT]
                                                                        |
[Станция: aplay 44.1kHz] <--SSH-- [Speaker] <-- [FishHttpTTS+Seam] <-- [BrainLLM] <-- [EchoFilter]
```

Подробный разбор аудиоконвейера, замеров AEC и альтернативного гибридного подхода с `quasar-bridge` — в [docs/architecture.md](docs/architecture.md).

## Требования

### Оборудование
- **Рутованная Яндекс Станция Лайт** с SSH-доступом (см. [station/README.md](station/README.md) и [yandex-station-extended](https://github.com/Marker284/yandex-station-extended)). Также проект может работать **локально** на любом Linux-ПК/Raspberry Pi с обычным микрофоном и колонкой (`STATION_ENABLED=0`, пустой `STATION_REMOTE`).
- **Linux-сервер или мини-ПК** в одной локальной сети с колонкой (x86_64 или ARM64, Python 3.11+, 1–2 ядра CPU достаточно, GPU не требуется).

### Внешние API и модели
- **Vosk** (офлайн, бесплатно): русская компактная модель [`vosk-model-small-ru-0.22`](https://alphacephei.com/vosk/models) (~45 МБ).
- **Deepgram API Key**: потоковое распознавание речи (`nova-3`, поддерживает русский язык).
- **Fish Audio API Key**: потоковый синтез речи (TTS).
- **LLM API Key** (любой один или несколько): **Groq** (быстрый и есть бесплатный тариф), **Anthropic**, **OpenAI** или любой OpenAI-совместимый сервер (OpenRouter, Ollama, vLLM).

## Быстрый старт

### 1. Подготовьте колонку

Следуйте инструкции в [station/README.md](station/README.md): получите SSH-доступ, сделайте резервную копию `/etc/init.d/S99quasar`, скопируйте на колонку `station/voice-mode`, `station/station-led`, `station/S99quasar` и переключите её в кастомный режим:

```bash
ssh -p 2222 root@192.168.1.50 "/data/opt/bin/voice-mode custom"
```

### 2. Установите зависимости на сервере

```bash
git clone https://github.com/elstatic/yandex-station-ai.git
cd yandex-station-ai

python3 -m venv venv
source venv/bin/activate
pip install -U pip
pip install -r requirements.txt

# Опционально: музыка, узнавание голоса владельца, WebRTC AEC
# pip install -r requirements-extras.txt
```

### 3. Скачайте офлайн-модель Vosk

```bash
mkdir -p models
curl -L https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip -o /tmp/vosk.zip
unzip /tmp/vosk.zip -d models/
rm /tmp/vosk.zip
```

### 4. Настройте `.env`

```bash
cp .env.example .env
# Заполните DEEPGRAM_API_KEY, FISH_AUDIO_API_KEY, GROQ_API_KEY (или ANTHROPIC_API_KEY / OPENAI_API_KEY)
# и укажите IP вашей колонки в STATION_REMOTE
```

При желании скопируйте и настройте промпты под себя:

```bash
cp prompts/assistant-fast.md.example prompts/assistant-fast.md
# и укажите ASSISTANT_PROMPT=./prompts/assistant-fast.md в .env
```

### 5. Запустите и проверьте

```bash
venv/bin/python -m src.assistant
```

Скажите слово-активатор (по умолчанию: **«Ассистент»**, **«Джарвис»** или **«Колонка»**) или нажмите верхнюю сенсорную кнопку на станции — кольцо загорится, и можно разговаривать.

### 6. Установка как systemd-сервис

```bash
sudo cp systemd/station-ai.service /etc/systemd/system/station-ai.service
# Отредактируйте User и пути в /etc/systemd/system/station-ai.service

sudo mkdir -p /etc/systemd/system/station-ai.service.d
sudo cp systemd/yandex-lite.conf.example /etc/systemd/system/station-ai.service.d/yandex-lite.conf
# Укажите IP вашей колонки и путь к known_hosts в yandex-lite.conf

sudo systemctl daemon-reload
sudo systemctl enable --now station-ai
sudo journalctl -u station-ai -f
```

## Основные переменные конфигурации

Полный список с комментариями смотрите в [`.env.example`](.env.example).

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `DEEPGRAM_API_KEY` | — | Ключ Deepgram для потокового STT |
| `FISH_AUDIO_API_KEY` | — | Ключ Fish Audio для TTS |
| `FISH_VOICE_ID` | `""` | ID голоса Fish Audio |
| `BRAIN_MODE` | `talker` | `talker` \| `api` \| `claude` \| `codex` \| `cmd` |
| `LLM_MODELS` | авто по ключам | Цепочка моделей `provider:model` через запятую |
| `DOER_MODE` | `none` | Фоновый агент для `[[TASK: ...]]`: `none` \| `claude` \| `codex` \| `cmd` |
| `WAKE_WORDS` | `ассистент,джарвис,колонка` | Слова-активаторы для офлайн-споттера Vosk |
| `STATION_ENABLED` | `0` (`1` в `.env.example`) | Включить LED-кольцо, кнопки и голосовую громкость колонки |
| `STATION_REMOTE` | `""` | SSH-команда до колонки (пусто = локальный ALSA) |
| `MIC_CHANNELS` | `""` (`6:0,1,2,3` для Лайт) | Формат `<всего>:<индексы микрофонов>` |
| `AEC_REF_CHANNEL` | `""` (`4` для Лайт) | Канал аппаратного loopback динамика для AEC |
| `AEC_ENGINE` | `fdaf` | `fdaf` (−21 дБ, встроенный) или `webrtc` (−8 дБ, `livekit`) |
| `WHISPER_ENABLED` | `1` | Детекция шёпота по тональности речи |
| `OWNER_BARGE` / `OWNER_ONLY` | `0` | Проверка голоса владельца через `src/speaker/` |
| `YANDEX_MUSIC_TOKEN_FILE` | — | Токен Яндекс Музыки (получить: `python -m src.ym_login`) |
| `YANDEX_IOT_TOKEN` | — | OAuth-токен для управления Умным домом Яндекса |

## Переключение между ИИ-ассистентом и Алисой

На колонке установлен скрипт `/data/opt/bin/voice-mode`:

```bash
# Включить кастомного ИИ-ассистента
ssh -p 2222 root@192.168.1.50 "/data/opt/bin/voice-mode custom"
sudo systemctl start station-ai

# Вернуть штатную Алису
sudo systemctl stop station-ai
ssh -p 2222 root@192.168.1.50 "/data/opt/bin/voice-mode alice"

# Проверить текущий режим
ssh -p 2222 root@192.168.1.50 "/data/opt/bin/voice-mode status"
```

## Полезные утилиты

- `bin/station-play <файл-или-url> | --pause | --resume | --stop | --status | --volume 0.5` — управление воспроизведением музыки через Unix-сокет ассистента.
- `bin/station-volume [50% | 10%+ | 10%-]` — управление громкостью колонки.
- `python -m src.ym_login` — авторизация в Яндекс Музыке по одноразовому коду (OAuth Device Flow).
- `python -m src.speaker.enroll` — сборка голосового профиля владельца (см. [src/speaker/README.md](src/speaker/README.md)).

## Документация и Agent Skill

- [station/README.md](station/README.md) — подготовка колонки, установка скриптов, откат.
- [docs/architecture.md](docs/architecture.md) — устройство аудиоконвейера, FDAF AEC, шёпот, Talker+Doer, гибридный вариант через `quasar-bridge`.
- [docs/troubleshooting.md](docs/troubleshooting.md) — решение реальных проблем (зависшие семафоры ALSA `dmix`, нулевой `PDM Gain`, шёпот в Vosk, щелчки Fish Audio).
- [skills/yandex-station-ai/SKILL.md](skills/yandex-station-ai/SKILL.md) — готовый **Agent Skill**: отдайте этот файл вашему ИИ-агенту (Claude Code, Codex, OpenClaw и др.), и он поможет настроить колонку, сервер, сервис и диагностировать неполадки.

## Лицензия

[MIT](LICENSE)
