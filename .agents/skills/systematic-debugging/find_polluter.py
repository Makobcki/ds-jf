#!/usr/bin/env python3
# Bisection script to find which test creates unwanted files/state or changes global PyTorch seeds
# Usage: python find_polluter.py <file_or_dir_to_check> <test_dir>
# Example: python find_polluter.py 'tmp_tensor_cache.pt' 'tests/'

import glob
import os
import subprocess
import sys


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <file_to_check> <test_dir>")
        print(f"Example: {sys.argv[0]} 'tmp_tensor_cache.pt' 'tests/'")
        sys.exit(1)

    pollution_check = sys.argv[1]
    test_dir = sys.argv[2]

    print(f"🔍 Searching for test that creates: {pollution_check}")
    print(f"Test directory: {test_dir}\n")

    test_files = sorted(glob.glob(os.path.join(test_dir, "**", "test_*.py"), recursive=True))
    total = len(test_files)

    if total == 0:
        print("No test files found!")
        sys.exit(1)

    print(f"Found {total} test files\n")

    for count, test_file in enumerate(test_files, 1):
        if os.path.exists(pollution_check):
            print(f"⚠️  Pollution already exists before test {count}/{total}")
            print(f"   Skipping: {test_file}")
            continue

        print(f"[{count}/{total}] Testing: {test_file}")

        # Run the test using uv run pytest
        subprocess.run(
            ["uv", "run", "pytest", test_file, "-q"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        if os.path.exists(pollution_check):
            print("\n🎯 FOUND POLLUTER!")
            print(f"   Test: {test_file}")
            print(f"   Created: {pollution_check}\n")
            print("To investigate:")
            print(f"  uv run pytest {test_file}    # Run just this test")
            sys.exit(1)

    print("\n✅ No polluter found - all tests clean!")
    sys.exit(0)


if __name__ == "__main__":
    main()
