---
name: yandex-station-ai
description: Настройка, запуск, переключение режимов и диагностика открытого ИИ-ассистента на рутованной Яндекс Станции Лайт (yandex-station-ai). Используйте, когда пользователь хочет установить ассистента, настроить ключи/промпты/музыку/умный дом, переключить колонку между ИИ и Алисой или починить звук/LED/кнопки.
---

# Agent Skill: Yandex Station AI

Этот навык помогает ИИ-агенту пошагово развернуть, настроить и обслуживать голосовой ассистент **yandex-station-ai** на связке **рутованная Яндекс Станция Лайт + Linux-сервер**.

## Когда применять навык

- Первичная установка проекта на сервере и подготовка скриптов на колонке.
- Настройка `.env` (API-ключи Deepgram, Fish Audio, Groq/Anthropic/OpenAI, слова-активаторы, фоновый агент Doer, прокси).
- Настройка systemd-сервиса и drop-in для Яндекс Станции Лайт.
- Подключение дополнительных модулей: Яндекс Музыка (`src/ym_login.py`), Умный дом Яндекса (`src/smart_home.py`), распознавание голоса владельца (`src/speaker/enroll.py`).
- Переключение колонки между кастомным ИИ-ассистентом и штатной Алисой (`voice-mode custom | alice | status`).
- Диагностика проблем со звуком, эхом, микрофонами, LED-кольцом, кнопками и сетевыми разрывами.

## Ключевые файлы репозитория

- `src/assistant.py` — главный Pipecat-конвейер (`python -m src.assistant`).
- `src/station_io.py`, `src/fdaf.py`, `src/denoise.py`, `src/seam.py` — FDAF AEC (−21 дБ), AGC/RNNoise, сглаживание швов Fish, LED/кнопки, детектор шёпота.
- `src/fastbrain.py`, `src/brain.py`, `src/talker.py` — потоковый LLM-клиент (Groq/Anthropic/OpenAI), фабрика мозгов, двухуровневый Talker+Doer.
- `src/music.py`, `src/ym_login.py`, `src/smart_home.py` — опциональные музыка и Умный дом Яндекса.
- `src/speaker/` — опциональное распознавание голоса владельца (`sherpa-onnx` CAM++).
- `station/` — скрипты для колонки (`voice-mode`, `S99quasar`, `station-led`) и `station/README.md`.
- `systemd/` — шаблон `station-ai.service` и drop-in `yandex-lite.conf.example`.
- `bin/station-play`, `bin/station-volume` — CLI-утилиты плеера и громкости.
- `docs/architecture.md`, `docs/troubleshooting.md` — подробная архитектура и справочник по неполадкам.

## Пошаговый алгоритм настройки

### Шаг 1. Проверить окружение и SSH-доступ к колонке
1. Уточните у пользователя IP-адрес и SSH-порт колонки (обычно порт `2222`, пользователь `root`) либо локальный режим без колонки.
2. Проверьте SSH без пароля:
   ```bash
   ssh -T -p 2222 -o BatchMode=yes -o ConnectTimeout=5 root@<STATION_IP> "uname -a; ls /sys/class/leds/"
   ```
3. Если доступа ещё нет — направьте пользователя к `station/README.md` и репозиторию `Marker284/yandex-station-extended`.

### Шаг 2. Сделать бэкап и установить скрипты на колонку
1. Сохраните резервную копию штатного `/etc/init.d/S99quasar` до любых правок.
2. Скопируйте `station/voice-mode` → `/data/opt/bin/voice-mode`, `station/station-led` → `/data/opt/bin/station-led`, `station/S99quasar` → `/etc/init.d/S99quasar` и выполните `chmod +x`.
3. Переключите колонку в кастомный режим:
   ```bash
   ssh -p 2222 root@<STATION_IP> "/data/opt/bin/voice-mode custom"
   ```
4. Проверьте LED-кольцо (`station-led listening`, `station-led off`) и 6-канальный захват:
   ```bash
   ssh -p 2222 root@<STATION_IP> "arecord -d 1 -D plug:multi_capture -f S16_LE -r 16000 -c 6 -t raw | wc -c"
   ```
   Должно быть ~192000 байт.

### Шаг 3. Развернуть Python-окружение на сервере
1. Создайте `venv` и установите `requirements.txt` (и `requirements-extras.txt`, если нужны музыка или speaker verification).
2. Убедитесь, что скачана офлайн-модель Vosk (`vosk-model-small-ru-0.22`) в `models/vosk-model-small-ru-0.22` (или указан путь `VOSK_MODEL_DIR`).
3. Создайте `.env` из `.env.example`, не записывая реальные ключи в отслеживаемые git-файлы.
4. Проверьте обязательные ключи: `DEEPGRAM_API_KEY`, `FISH_AUDIO_API_KEY`, и хотя бы один LLM-ключ (`GROQ_API_KEY`, `ANTHROPIC_API_KEY` или `OPENAI_API_KEY`).

### Шаг 4. Проверить запуск и настроить systemd
1. Пробный запуск в терминале: `venv/bin/python -m src.assistant`.
2. Убедитесь, что в логе нет ошибок подключения к Deepgram/Fish/LLM и что колонка реагирует на `WAKE_WORDS` или верхнюю кнопку.
3. Установите `systemd/station-ai.service` и drop-in `systemd/yandex-lite.conf.example` (обязательно сохраните `ExecStartPre` с очисткой `ipcrm -M 0x400 / 0x401 / -S 0x400`!).
4. Активируйте сервис: `sudo systemctl daemon-reload && sudo systemctl enable --now station-ai`.

## Быстрая диагностика типовых сбоев

- **Нет звука / `aplay` завис:** очистите зависшие процессы и семафоры ALSA `dmix` на колонке:
  `killall arecord aplay cat 2>/dev/null; ipcrm -M 0x400 0x401; ipcrm -S 0x400`.
- **Микрофоны пишут нули:** выполните на колонке `amixer -q cset name="PDM Gain" 36` и проверьте `/etc/init.d/S99quasar`.
- **Не слышит шёпот:** проверьте `VOSK_QUIET=40`, `WHISPER_ENABLED=1`, `WHISPER_TONAL_THRESHOLD=0.12`.
- **Слышит собственное эхо:** проверьте `MIC_CHANNELS=6:0,1,2,3`, `AEC_REF_CHANNEL=4`, `AEC_ENGINE=fdaf`, `STRICT_ECHO_RATIO=0.6`, `BARGE_MODE=webwords`.
- **Щелчки на длинных ответах:** убедитесь, что `SEAM_FIX=1` и `FISH_TRANSPORT=http`.
- **Вернуть Алису:** остановите `station-ai` на сервере и выполните `/data/opt/bin/voice-mode alice` на колонке.

## Правила безопасности для агента

- Никогда не коммитьте `.env`, `secrets/`, `known_hosts`, `owner.npy`, `samples/` и логи в git.
- Перед изменением `/etc/init.d/S99quasar` на колонке всегда делайте резервную копию.
- При отладке не выводите значения API-ключей и OAuth-токенов в открытый текст.
