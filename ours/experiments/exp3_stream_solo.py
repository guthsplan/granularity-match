import argparse


def main():
    parser = argparse.ArgumentParser(description="Placeholder for single-stream ablations.")
    parser.add_argument("--stream", choices=["geo", "sem"], required=True)
    args = parser.parse_args()

    print("exp3_stream_solo scaffold is ready.")
    print(f"stream={args.stream}")
    print("Next step: plug in the evaluation loop and report the solo-stream accuracy.")


if __name__ == "__main__":
    main()
