# Подготовка Яндекс Станции Лайт

Этот каталог содержит скрипты, которые устанавливаются на рутованную **Яндекс Станцию Лайт** (и совместимые модели на Amlogic/Buildroot) для работы в режиме полной замены Алисы с возможностью мгновенного возврата к штатной Алисе.

## 1. Получение root-доступа и отключение OTA

Для рутования и первичной настройки колонки используйте подробную документацию и инструменты сообщества:

- **[yandex-station-extended](https://github.com/Marker284/yandex-station-extended)** — документация по моделям, прошивке, отключению OTA, LED и звуку.
- **[lite-kit](https://github.com/krevetkqqq/lite-kit)** — набор для прошивки и SSH-доступа на Яндекс Станцию Лайт.

После получения SSH-доступа (обычно `ssh -p 2222 root@<IP_КОЛОНКИ>`):

1. Настройте вход по SSH-ключу без пароля (`~/.ssh/authorized_keys` или `/root/.ssh/authorized_keys` / `/etc/dropbear/authorized_keys` — в зависимости от образа Dropbear/OpenSSH на вашей прошивке).
2. Сохраните отпечаток хоста колонки в отдельный файл `secrets/station_known_hosts` на сервере:
   ```bash
   mkdir -p secrets
   ssh-keyscan -p 2222 192.168.1.50 > secrets/station_known_hosts
   ```
3. Отключите автообновления OTA (по инструкции `yandex-station-extended`), чтобы штатное обновление не перезаписало rootfs.

## 2. Резервная копия перед изменениями

**Обязательно** сохраните штатный `/etc/init.d/S99quasar` и ключевые конфиги на сервер до внесения правок:

```bash
STATION="root@192.168.1.50"
ssh -p 2222 $STATION "tar -czf - /etc/init.d/S99quasar /system/vendor/quasar/quasar.cfg" > station-backup.tar.gz
```

## 3. Установка скриптов на колонку

Скопируйте три скрипта на колонку:

```bash
STATION="root@192.168.1.50"
ssh -p 2222 $STATION "mkdir -p /data/opt/bin"

scp -P 2222 station/voice-mode  $STATION:/data/opt/bin/voice-mode
scp -P 2222 station/station-led $STATION:/data/opt/bin/station-led
scp -P 2222 station/S99quasar   $STATION:/etc/init.d/S99quasar

ssh -p 2222 $STATION "chmod +x /data/opt/bin/voice-mode /data/opt/bin/station-led /etc/init.d/S99quasar"
```

### Что делает каждый скрипт

- `voice-mode` (`/data/opt/bin/voice-mode`):
  - `voice-mode custom` — создаёт флаг `/data/opt/custom-voice-mode`, останавливает процессы Алисы (`quasar_launcher2`, `maind`) и выставляет `PDM Gain 36` (без Алисы усиление PDM-микрофонов остаётся равным 0).
  - `voice-mode alice` — удаляет флаг, останавливает `arecord`/`aplay` и запускает штатную Алису через `/etc/init.d/S99quasar start`.
  - `voice-mode status` — показывает текущий режим и статус процессов Алисы.
- `S99quasar` (`/etc/init.d/S99quasar`):
  - При загрузке проверяет наличие `/data/opt/custom-voice-mode`. Если файл есть — не запускает Алису, проверяет сетевой ADB, выставляет `PDM Gain 36` и `Master 35%`. Если файла нет — передаёт управление штатному `/system/vendor/quasar/onboot.sh`.
- `station-led` (`/data/opt/bin/station-led`):
  - Управляет RGB-кольцом (`/sys/class/leds/micro:{red,green,blue}:ring{1,2,3}`) напрямую через sysfs и умеет воспроизводить штатные `.led`-анимации из `/system/vendor/quasar/ledpatterns/`.
  - Поддерживает команды: `off`, `mute`, `level <0-100>`, `listening`, `thinking`, `speaking`, `error`, а также любое имя файла `<name>.led`.

## 4. Проверка колонки перед запуском ассистента

```bash
STATION="ssh -p 2222 root@192.168.1.50"

# Переключить в режим кастомного ассистента
$STATION "/data/opt/bin/voice-mode custom"

# Проверить подсветку кольца
$STATION "/data/opt/bin/station-led listening"
sleep 2
$STATION "/data/opt/bin/station-led level 60"
sleep 1
$STATION "/data/opt/bin/station-led off"

# Проверить захват 6 каналов (4 микрофона + loopback динамика)
$STATION "arecord -d 2 -D plug:multi_capture -f S16_LE -r 16000 -c 6 -t raw | wc -c"
# Ожидается ~384000 байт (16000 * 2 * 6 * 2)

# Проверить воспроизведение и громкость
$STATION "amixer sget Master"
```

## 5. Переключение режимов и откат

- Включить ИИ-ассистента:
  ```bash
  ssh -p 2222 root@192.168.1.50 "/data/opt/bin/voice-mode custom"
  sudo systemctl start station-ai
  ```
- Вернуть штатную Алису (без перепрошивки и перезагрузки):
  ```bash
  sudo systemctl stop station-ai
  ssh -p 2222 root@192.168.1.50 "/data/opt/bin/voice-mode alice"
  ```
- Полный откат к заводскому `S99quasar`:
  ```bash
  ssh -p 2222 root@192.168.1.50 "rm -f /data/opt/custom-voice-mode /data/opt/bin/voice-mode /data/opt/bin/station-led"
  # Восстановите /etc/init.d/S99quasar из station-backup.tar.gz и перезагрузите колонку
  ```
