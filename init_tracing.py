"""Create private local bootstrap credentials once. Keep them with the volumes."""
import os
import secrets

if __name__ == "__main__":
    with open(".env.tracing", "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as file:
        for key in ("AUTH", "SALT", "ENCRYPTION", "PG", "CH", "REDIS", "STORAGE", "ADMIN"):
            print(f"CSV_{key}={secrets.token_hex(32)}", file=file)
        print(f"CSV_TRACE_PUBLIC=pk-lf-{secrets.token_hex(16)}", file=file)
        print(f"CSV_TRACE_SECRET=sk-lf-{secrets.token_hex(24)}", file=file)
