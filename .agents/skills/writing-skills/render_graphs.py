#!/usr/bin/env python3
"""Render graphviz diagrams from a skill's SKILL.md to SVG files.

Usage:
  python render_graphs.py <skill-directory>           # Render each diagram separately
  python render_graphs.py <skill-directory> --combine # Combine all into one diagram

Extracts all ```dot blocks from SKILL.md and renders to SVG.
Useful for helping your human partner visualize the ML process flows.

Requires: graphviz (dot) installed on system
"""

import re
import subprocess
import sys
from pathlib import Path


def extract_dot_blocks(markdown: str):
    blocks = []
    # Regex to find ```dot ... ``` blocks
    regex = re.compile(r"```dot\n(.*?)```", re.DOTALL)
    for match in regex.finditer(markdown):
        content = match.group(1).strip()

        # Extract digraph name
        name_match = re.search(r"digraph\s+(\w+)", content)
        name = name_match.group(1) if name_match else f"graph_{len(blocks) + 1}"

        blocks.append({"name": name, "content": content})

    return blocks


def extract_graph_body(dot_content: str) -> str:
    match = re.search(r"digraph\s+\w+\s*\{([\s\S]*)\}", dot_content)
    if not match:
        return ""

    body = match.group(1)
    body = re.sub(r"^\s*rankdir\s*=\s*\w+\s*;?\s*$", "", body, flags=re.MULTILINE)
    return body.strip()


def combine_graphs(blocks, skill_name: str) -> str:
    bodies = []
    for i, block in enumerate(blocks):
        body = extract_graph_body(block["content"])
        indented_body = "\n".join("  " + line for line in body.split("\n"))
        cluster = f"""  subgraph cluster_{i} {{
    label="{block["name"]}";
{indented_body}
  }}"""
        bodies.append(cluster)

    combined_bodies = "\n\n".join(bodies)

    return f"""digraph {skill_name}_combined {{
  rankdir=TB;
  compound=true;
  newrank=true;

{combined_bodies}
}}"""


def render_to_svg(dot_content: str) -> bytes:
    try:
        result = subprocess.run(
            ["dot", "-Tsvg"], input=dot_content.encode("utf-8"), capture_output=True, check=True
        )
        return result.stdout
    except subprocess.CalledProcessError as err:
        print("Error running dot:", err.stderr.decode("utf-8"), file=sys.stderr)
        return None
    except FileNotFoundError:
        print("Error: graphviz (dot) not found.", file=sys.stderr)
        sys.exit(1)


def main():
    args = sys.argv[1:]
    combine = "--combine" in args
    skill_dir_arg = next((a for a in args if not a.startswith("--")), None)

    if not skill_dir_arg:
        print("Usage: python render_graphs.py <skill-directory> [--combine]", file=sys.stderr)
        print("\nOptions:", file=sys.stderr)
        print("  --combine    Combine all diagrams into one SVG", file=sys.stderr)
        print("\nExample:", file=sys.stderr)
        print("  python render_graphs.py ../subagent-driven-development", file=sys.stderr)
        sys.exit(1)

    skill_dir = Path(skill_dir_arg).resolve()
    skill_file = skill_dir / "SKILL.md"
    skill_name = skill_dir.name.replace("-", "_")

    if not skill_file.exists():
        print(f"Error: {skill_file} not found", file=sys.stderr)
        sys.exit(1)

    with open(skill_file, encoding="utf-8") as f:
        markdown = f.read()

    blocks = extract_dot_blocks(markdown)

    if not blocks:
        print(f"No ```dot blocks found in {skill_file}")
        sys.exit(0)

    print(f"Found {len(blocks)} diagram(s) in {skill_dir.name}/SKILL.md")

    output_dir = skill_dir / "diagrams"
    output_dir.mkdir(exist_ok=True)

    if combine:
        combined = combine_graphs(blocks, skill_name)
        svg = render_to_svg(combined)
        if svg:
            output_path = output_dir / f"{skill_name}_combined.svg"
            with open(output_path, "wb") as f:
                f.write(svg)
            print(f"  Rendered: {skill_name}_combined.svg")

            dot_path = output_dir / f"{skill_name}_combined.dot"
            with open(dot_path, "w", encoding="utf-8") as f:
                f.write(combined)
            print(f"  Source: {skill_name}_combined.dot")
        else:
            print("  Failed to render combined diagram", file=sys.stderr)
    else:
        for block in blocks:
            svg = render_to_svg(block["content"])
            if svg:
                output_path = output_dir / f"{block['name']}.svg"
                with open(output_path, "wb") as f:
                    f.write(svg)
                print(f"  Rendered: {block['name']}.svg")
            else:
                print(f"  Failed: {block['name']}", file=sys.stderr)

    print(f"\nOutput: {output_dir}/")


if __name__ == "__main__":
    main()
