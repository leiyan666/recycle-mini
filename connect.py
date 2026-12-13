"""Read-only Reachy Mini SDK diagnostic."""
import argparse
import socket

from config import CONNECT_TIMEOUT, HOST, PORT


def main() -> None:
    from reachy_mini import ReachyMini
    from reachy_mini.io.ws_client import WSClient

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=HOST)
    args = parser.parse_args()
    print(f"SDK import OK ({ReachyMini.__name__}).", flush=True)
    try:
        with socket.create_connection((args.host, PORT), CONNECT_TIMEOUT):
            pass
        client = WSClient(args.host, PORT)
        try:
            client.wait_for_connection(timeout=CONNECT_TIMEOUT)
            head, antennas = client.get_current_joints()
            print(f"Read {len(head)} head joints and antenna positions {antennas} (radians).")
        finally:
            client.disconnect()
    except Exception as exc:
        parser.exit(1, f"Read-only diagnostic failed: {exc}\n")


if __name__ == "__main__":
    main()
