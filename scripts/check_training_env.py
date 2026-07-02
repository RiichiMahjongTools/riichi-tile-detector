from __future__ import annotations

import platform
import sys


def main() -> None:
    print(f"python={sys.version.split()[0]} platform={platform.platform()}")
    try:
        import torch

        print(f"torch={torch.__version__}")
        print(f"cuda_available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"cuda_runtime={torch.version.cuda}")
            print(f"gpu={torch.cuda.get_device_name(0)}")
    except Exception as exc:  # pragma: no cover - diagnostic script
        print(f"torch_check_error={exc!r}")

    try:
        import ultralytics

        print(f"ultralytics={ultralytics.__version__}")
    except Exception as exc:  # pragma: no cover - diagnostic script
        print(f"ultralytics_check_error={exc!r}")


if __name__ == "__main__":
    main()
