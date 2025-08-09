import argparse

# Initialize parser
parser = argparse.ArgumentParser(description="CLI with default values")

# Add optional arguments with defaults
parser.add_argument("--name", default="Guest", help="Your name (default: Guest)")
parser.add_argument("--age", type=int, default=25, help="Your age (default: 25)")
parser.add_argument("--verbose", action="store_true", help="Print extra information")

# Parse the arguments
args = parser.parse_args()

# Use the arguments
print(f"Hello, {args.name}. You are {args.age} years old.")
if args.verbose:
    print("Verbose mode is on.")
