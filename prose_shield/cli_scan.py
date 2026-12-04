import argparse
import json
from pathlib import Path
from .model_runtime import scan


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file",type=Path)
    parser.add_argument("--discipline",required=True)
    parser.add_argument("--artifact",type=Path,required=True)
    parser.add_argument("--architecture", choices=["dual_scale", "v2", "v2_2"], default="dual_scale",
                        help="Choose the backbone for sentence and section attributions")
    parser.add_argument("--json-out",type=Path)
    args = parser.parse_args(argv)
    report = scan(args.input_file, args.discipline, args.artifact, architecture=args.architecture)
    output = json.dumps(report,indent=2,allow_nan=False)
    if args.json_out:
        args.json_out.write_text(output,encoding="utf8")
    else:
        print(output)


if __name__=="__main__":
    main()
