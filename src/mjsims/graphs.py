"""Show live training graphs in the browser. Stop with Ctrl+C."""

import socket
import sys
import time

from tensorboard.program import TensorBoard


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "logs/rsl_rl"
    board = TensorBoard()
    board.configure(argv=[None, "--logdir", folder, "--port", "6006", "--load_fast=false",
                          "--reload_interval", "10"])
    # TensorBoard first checks that its port is free by connecting to it. Under WSL that can
    # hang for minutes instead of failing, so give up after a second.
    socket.setdefaulttimeout(1)
    url = board.launch()
    socket.setdefaulttimeout(None)
    print(f"Training graphs: {url}   (Ctrl+C to stop)", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
