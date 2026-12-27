"""Command line: python -m storyboard concepts.json --assets folder -o output"""
import argparse
import re
from pathlib import Path

from storyboard.concept import ConceptError, load_concept
from storyboard.render import FORMATS, render_storyboard


def hex_color(value: str) -> str:
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise argparse.ArgumentTypeError("use a hex colour such as #2446c8")
    return value


def folder(value: str) -> Path:
    if not Path(value).is_dir():
        raise argparse.ArgumentTypeError(f"{value} is not a folder")
    return Path(value)


def main() -> None:
    parser = argparse.ArgumentParser(prog="storyboard", description="Turn an ad concept into a storyboard.")
    parser.add_argument("concepts", type=Path, help="concepts JSON file")
    parser.add_argument("--concept", type=int, default=0, help="which concept, counting from 0")
    parser.add_argument("--variant", type=int, default=0, help="which set of suggested assets, counting from 0")
    parser.add_argument("--assets", type=folder, help="folder of images; anything missing is drawn as a placeholder")
    parser.add_argument("--format", choices=FORMATS, default="FS", help="FS is 320x480, MPU is 300x250")
    parser.add_argument("--brand", type=hex_color, default="#2446c8", help="brand colour, e.g. #2446c8")
    parser.add_argument("-o", "--output", type=Path, default=Path("output"))
    args = parser.parse_args()

    try:
        concept = load_concept(args.concepts, args.concept, args.variant)
    except (ConceptError, OSError, ValueError) as error:
        parser.error(str(error))
    for path in render_storyboard(concept, args.output, args.format, args.assets, args.brand):
        print(path)


if __name__ == "__main__":
    main()
