"""Interactive Yandex Music OAuth Device Flow login.

Prints a verification URL and short user code, waits for confirmation in a browser,
and saves the OAuth token to `YANDEX_MUSIC_TOKEN_FILE` (or `--out`) with mode 0600.
"""

import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description="Yandex Music OAuth Device Flow login")
    parser.add_argument(
        "--out",
        default=os.environ.get("YANDEX_MUSIC_TOKEN_FILE", "./secrets/ym-token.json"),
        help="Path to save the token JSON (default: YANDEX_MUSIC_TOKEN_FILE or ./secrets/ym-token.json)",
    )
    args = parser.parse_args()

    from yandex_music import Client

    def on_code(code):
        print("Откройте в браузере:", code.verification_url, flush=True)
        print("Введите код:       ", code.user_code, flush=True)

    tok = Client().device_auth(on_code=on_code)
    out_path = os.path.abspath(os.path.expanduser(args.out))
    os.makedirs(os.path.dirname(out_path), mode=0o700, exist_ok=True)
    old_umask = os.umask(0o177)
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "access_token": tok.access_token,
                    "refresh_token": tok.refresh_token,
                    "expires_in": tok.expires_in,
                },
                f,
                indent=2,
            )
    finally:
        os.umask(old_umask)

    me = Client(tok.access_token).init().me
    plus = getattr(me, "plus", None)
    status = "Plus active" if plus and plus.has_plus else "no Plus"
    print(f"OK: {me.account.display_name or me.account.login} ({status}) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
