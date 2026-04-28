import argparse


def main():
    parser = argparse.ArgumentParser(description="Placeholder for routing visualization.")
    parser.add_argument("--save_dir", type=str, default="./vis/routing")
    args = parser.parse_args()

    print("exp4_routing_vis scaffold is ready.")
    print(f"save_dir={args.save_dir}")
    print("Next step: collect router weights versus pose bins and failure modes.")


if __name__ == "__main__":
    main()
