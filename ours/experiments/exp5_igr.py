import argparse


def main():
    parser = argparse.ArgumentParser(description="Placeholder for IGR evaluation.")
    parser.add_argument("--save_dir", type=str, default="./vis/igr")
    args = parser.parse_args()

    print("exp5_igr scaffold is ready.")
    print(f"save_dir={args.save_dir}")
    print("Next step: measure how often the percentile-based IGR trigger improves target recovery.")


if __name__ == "__main__":
    main()
