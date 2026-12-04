import argparse
import json
from pathlib import Path
from .linter import diagnose


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file",type=Path)
    parser.add_argument("--discipline",required=True)
    parser.add_argument("--calibration",type=Path,required=False)
    parser.add_argument("--json-out",type=Path)
    args = parser.parse_args(argv)
    report = diagnose(args.input_file,args.discipline,args.calibration)
    output = json.dumps(report,indent=2,allow_nan=False)
    if args.json_out:
        args.json_out.write_text(output,encoding="utf8")
    else:
        print(output)


if __name__=="__main__":
    main()
