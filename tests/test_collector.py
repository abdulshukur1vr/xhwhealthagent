#!/usr/bin/env python3

import sys
import importlib


REQUIRED_DEPENDENCIES = [
    "psutil"
]


def check_dependencies():

    missing = []

    for package in REQUIRED_DEPENDENCIES:

        try:
            importlib.import_module(package)

        except ImportError:
            missing.append(package)


    if missing:

        print("--------------------------------")
        print("Dependency Error")
        print("--------------------------------")

        print(
            "Missing Python dependencies:"
        )

        for package in missing:
            print(
                f"  - {package}"
            )


        print("\nPlease activate xhwhealthagent environment and install dependencies:")
        print("")
        print("  source .venv/bin/activate")
        print("  pip3 install -r requirements.txt")
        print("")

        sys.exit(1)



def main():

    check_dependencies()


    from collector.platform.factory import get_collector


    print("--------------------------------")
    print("Collector Test")
    print("--------------------------------")


    collector = get_collector()


    print(
        "Using collector:",
        collector.name
    )


    try:

        telemetry = collector.collect()


        print("\n===== Telemetry Data =====")


        data = telemetry.to_dict()


        for key, value in data.items():

            print(f"\n{key}:")
            print(value)


        print("\n==========================")


    except Exception as e:

        print("--------------------------------")
        print("Collector Error")
        print("--------------------------------")

        print(e)

        sys.exit(1)



if __name__ == "__main__":
    main()
