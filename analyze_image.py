import argparse
from typing import List, Dict, Any

import cv2

from image_analyzer import analyze_image, draw_annotations


def _format_table(rows: List[Dict[str, Any]]) -> str:
    headers = ["Person", "Clothing"]
    str_rows = [[str(r["id"]), str(r["clothing"]).lower()] for r in rows]
    col_widths = [max(len(headers[i]), max((len(row[i]) for row in str_rows), default=0)) for i in range(2)]
    line_sep = "+".join(["".ljust(col_widths[0] + 2, "-") , "".ljust(col_widths[1] + 2, "-")])

    def fmt_row(cols):
        return "| " + cols[0].ljust(col_widths[0]) + " | " + cols[1].ljust(col_widths[1]) + " |"

    out = []
    out.append(fmt_row(headers))
    out.append("+" + line_sep + "+")
    for row in str_rows:
        out.append(fmt_row(row))
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description="Detect people and clothing colors in an image.")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--save", dest="save_path", default=None, help="Optional path to save annotated image")
    args = parser.parse_args()

    results = analyze_image(args.image)

    print(f"People detected: {len(results)}")
    if results:
        print(_format_table(results))

    if args.save_path:
        image_bgr = cv2.imread(args.image)
        annotated = draw_annotations(image_bgr, results)
        cv2.imwrite(args.save_path, annotated)
        print(f"Annotated image saved to: {args.save_path}")


if __name__ == "__main__":
    main()
